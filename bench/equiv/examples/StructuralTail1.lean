import bench.tritonbench_g.kldiv_compute.Kernels
import bench.tritonbench_g.kldiv_ops.Kernels
import bench.tritonbench_g.kldiv_triton.Kernels
import bench.tritonbench_g.chunk_cumsum_vector.Kernels
import bench.tritonbench_g.decay_cumsum.Kernels
import bench.tritonbench_g.reversed_cumsum.Kernels
import bench.tritonbench_g.softmax_flaggems.Kernels
import bench.tritonbench_g.softmax_reducev.Kernels
import bench.tritonbench_g.spinning_lock_reduction.Kernels
import bench.tritonbench_g.token_softmax_bloom.Kernels
import bench.tritonbench_g.token_softmax_llama.Kernels
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.Locality
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Issue #2692 Batch 4: Opaque-FP Structural Proofs for Final 11 KL-Div / Cumsum / Softmax / Reduction Triton Rows

Proves purely structural properties — **zero floating-point value, rounding, NaN, or tie claims** —
directly on the quoted Triton kernels on `main` under `bench/tritonbench_g/<row>/Kernels.lean`
for the final 11 supplemental group-(ii) Triton rows of #2692:

1. `kldiv_compute` (`KldivCompute.KernelDSL.originalForInputs`: `toAlgorithm?` projection across all
   supported `(pair, outType)` storage profiles; `GridStructural` for the `.fp32 .fp32 .fp32` profile)
2. `kldiv_ops` (`KldivOps.forwardKernel` for all `log_target : Bool` and `reduction : Nat`;
   `KldivOps.backwardKernel`: `toAlgorithm?` projection for all `(target, output)` storage profiles,
   `GridStructural` for `.fp32` output across both `log_target : Bool` targets)
3. `kldiv_triton` (`KldivTriton.forwardTemplateKernel` for all `logTarget : Bool` and `reduction : Nat`;
   `KldivTriton.backwardTemplateKernel` for all `logTarget : Bool`)
4. `chunk_cumsum_vector` (`ChunkCumsumVector.Kernels.sourceKernel`)
5. `decay_cumsum` (`DecayCumsum.forwardKernel`, `prepareKernel`, `backwardKernel`, all `Storage` profiles)
6. `reversed_cumsum` (`ReversedCumsum.Kernels.sourceKernel`)
7. `softmax_flaggems` (`SoftmaxFlaggemsFiniteSeedV2.forward_noninner`, `forward_inner`,
   `backward_noninner`, `backward_inner`, both `ONE_TILE_PER_CTA = true` and `false`)
8. `softmax_reducev` (`SoftmaxReduceVNegInfChecked.FPValue.typedKernel`: `toAlgorithm?` projection
   for all `FloatDType` profiles; `GridStructural` for `.fp32` / `FPValue.source` with tight
   data-dependent read domain over `B_Seqlen`, `B_Start_Loc`, `B_Loc`, `Logics`, `V`)
9. `spinning_lock_reduction` (`SpinningLock.reductionSource` & `areaSource`: named refusal —
   uses `PastedControlSource.Invocation` with `while`, `tl.atomic_cas`, `tl.atomic_xchg`, and
   `tl.debug_barrier`, outside `ComputeKernel.toAlgorithm?` and `GridLaunchedOrdinary`;
   no frame, locality, or `GridStructural` claim; pure index-arithmetic disjointness lemma only)
10. `token_softmax_bloom` (original `_fwd_kernel_token_softmax` — identical verbatim to
    `token_softmax_llama.py:10-32`, quoted as `TokenSoftmaxLlama.Strided.sourceKernel`, all `FloatDType`
    profiles — plus an extra candidate theorem on `TokenSoftmaxBloom.indexCommutedSource`, with tight
    data-dependent read domain over `B_Seqlen`, `B_Start_Loc`, `Logics`)
11. `token_softmax_llama` (`TokenSoftmaxLlama.Strided.sourceKernel`, all `FloatDType` profiles,
    with tight data-dependent read domain over `B_Seqlen`, `B_Start_Loc`, `Logics`)

For every `toAlgorithm?`-accepted kernel, `GridStructural` (or `GridStructuralIndirect` when
output addresses depend on read-only batch metadata) establishes:
1. **Exact projection**: `ComputeKernel.toAlgorithm? = Except.ok k.toAlgKernel`.
2. **Ordinary whole-grid launch existence**: `∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)`.
3. **Cross-program write-disjointness / ownership**: distinct grid programs own pairwise disjoint
   `WriteFootprint`s (`WriteFootprint.disjoint (own idx₁) (own idx₂)`), proved arithmetically from
   stride/layout premises (no self-premises).
4. **In-bounds writes against wrapper allocations**: every cell in `own idx` (and hence every cell
   modified by any ordinary launch, via `WriteWithin`) lies strictly below the wrapper-allocated
   region extent (`in_bounds` + per-kernel `*_foot_inBounds`).
5. **Whole-grid exterior write frame**: in every ordinary launch, every cell outside `⋃ idx, own idx`
   retains its initial memory content (`F.mem r o = s.mem r o`).
6. **Tight per-program AND whole-grid merged read locality (opaque FP payload)**: both per-program
   `exec` (`prog_read_locality`) and whole-grid `GridLaunchedOrdinary` (`merged_read_locality`)
   produce identical final cells on `own idx` whenever two initial states agree on `readDom idx`
   (even when other rows/blocks or initial output cells differ). -/

namespace VeriTile.Bench.Equiv.Examples.StructuralTail1

open VeriTile.Triton

noncomputable section
set_option maxHeartbeats 1600000

/-! ## Section 0: Opaque-FP Structural Engine -/

/-- Single-region wrapper allocation bound map (`sz` on `reg`, `0` elsewhere). -/
def regionAlloc (reg : RegionName) (sz : Nat) : RegionName → Nat :=
  fun r => if r = reg then sz else 0

/-- Two-region wrapper allocation bound map (`sz` on `r₁` or `r₂`, `0` elsewhere). -/
def regionAlloc2 (r₁ r₂ : RegionName) (sz : Nat) : RegionName → Nat :=
  fun r => if r = r₁ ∨ r = r₂ then sz else 0

/-- Three-region wrapper allocation bound map (`sz` on `r₁`, `r₂`, or `r₃`, `0` elsewhere). -/
def regionAlloc3 (r₁ r₂ r₃ : RegionName) (sz : Nat) : RegionName → Nat :=
  fun r => if (r = r₁ ∨ r = r₂) ∨ r = r₃ then sz else 0

/-- Structural whole-grid contract for a projected Triton kernel `k` over grid `g` with
per-program owned output footprint `own`, tight per-program input/reduction read domain `readDom`,
and wrapper allocation extent map `alloc`. Makes zero claims about the numerical value stored
in any floating-point cell. -/
structure GridStructural (k : Kernel) (g : Grid)
    (own readDom : GridIndex g → WriteFootprint) (alloc : RegionName → Nat) (s : BlockState) : Prop where
  /-- An ordinary disjoint-write whole-grid launch exists. -/
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)
  /-- Distinct grid programs own pairwise disjoint output footprints. -/
  disjoint : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
    WriteFootprint.disjoint (own idx₁) (own idx₂)
  /-- Every cell in every program's owned write footprint stays strictly inside `alloc`. -/
  in_bounds : ∀ idx r o, own idx (r, o) → o < alloc r
  /-- Every ordinary launch preserves every cell outside the union of active owned outputs. -/
  frame : ∀ F, Kernel.GridLaunchedOrdinary k g s F →
    ∀ r o, (∀ idx, ¬ own idx (r, o)) → F.mem r o = s.mem r o
  /-- Per-program read locality: two executions of program `idx` whose initial memories agree
  on `readDom idx` produce identical final cells on `own idx`. -/
  prog_read_locality : ∀ m idx F₁ F₂,
    exec k (s.withGridIndex idx) = some F₁ →
    exec k ({ s with mem := m }.withGridIndex idx) = some F₂ →
    (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
    ∀ r o, own idx (r, o) → F₂.mem r o = F₁.mem r o
  /-- Whole-grid merged read locality: any two ordinary whole-grid launches whose initial memories
  agree on `readDom idx` produce identical final cells on `own idx`. -/
  merged_read_locality : ∀ m F₁ F₂,
    Kernel.GridLaunchedOrdinary k g s F₁ →
    Kernel.GridLaunchedOrdinary k g { s with mem := m } F₂ →
    ∀ idx, (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      ∀ r o, own idx (r, o) → F₂.mem r o = F₁.mem r o

/-- Structural whole-grid contract for indirect-write kernels whose per-program write footprint
`ownMem m idx` depends on read-only index metadata in memory `m` (e.g. `B_Start_Loc` / `B_Seqlen`
in `token_softmax_llama` / `token_softmax_bloom`). Per-program `prog_read_locality` needs agreement
only on `readDom idx`; whole-grid `merged_read_locality` additionally requires that other programs'
metadata-defined footprints in `m` remain disjoint from `ownMem s.mem idx`. -/
structure GridStructuralIndirect (k : Kernel) (g : Grid)
    (ownMem : (RegionName → Nat → MemCell) → GridIndex g → WriteFootprint)
    (readDom : GridIndex g → WriteFootprint) (alloc : RegionName → Nat) (s : BlockState) : Prop where
  /-- An ordinary disjoint-write whole-grid launch exists. -/
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)
  /-- Distinct grid programs own pairwise disjoint output footprints in `s.mem`. -/
  disjoint : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
    WriteFootprint.disjoint (ownMem s.mem idx₁) (ownMem s.mem idx₂)
  /-- Every cell in every program's owned write footprint in `s.mem` stays strictly inside `alloc`. -/
  in_bounds : ∀ idx r o, ownMem s.mem idx (r, o) → o < alloc r
  /-- Every ordinary launch preserves every cell outside `⋃ idx, ownMem s.mem idx`. -/
  frame : ∀ F, Kernel.GridLaunchedOrdinary k g s F →
    ∀ r o, (∀ idx, ¬ ownMem s.mem idx (r, o)) → F.mem r o = s.mem r o
  /-- Per-program read locality: depends only on agreement inside `readDom idx`. -/
  prog_read_locality : ∀ m idx F₁ F₂,
    exec k (s.withGridIndex idx) = some F₁ →
    exec k ({ s with mem := m }.withGridIndex idx) = some F₂ →
    (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
    ∀ r o, ownMem s.mem idx (r, o) → F₂.mem r o = F₁.mem r o
  /-- Whole-grid merged read locality: whenever `m` agrees on `readDom idx` and other programs'
  indirect write footprints in `m` do not collide with `ownMem s.mem idx`, both ordinary launches
  produce identical final cells on `ownMem s.mem idx`. -/
  merged_read_locality : ∀ m F₁ F₂,
    Kernel.GridLaunchedOrdinary k g s F₁ →
    Kernel.GridLaunchedOrdinary k g { s with mem := m } F₂ →
    ∀ idx, (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      (∀ j, j ≠ idx → WriteFootprint.disjoint (ownMem m j) (ownMem s.mem idx)) →
      ∀ r o, ownMem s.mem idx (r, o) → F₂.mem r o = F₁.mem r o

/-- Single-program structural contract: execution succeeds, writes stay inside `own`, and
any alternative memory agreeing on `readDom` produces the identical final cell on `own`. -/
def ProgramStructural (k : Kernel) (own readDom : WriteFootprint) (s : BlockState) : Prop :=
  ∃ F, exec k s = some F ∧
    BlockState.WriteWithin own s F ∧
    ∀ m, (∀ r o, readDom (r, o) → m r o = s.mem r o) →
      ∃ F', exec k { s with mem := m } = some F' ∧
        ∀ r o, own (r, o) → F'.mem r o = F.mem r o

/-- Helper: in any ordinary launch where other programs `j ≠ idx` cannot write into `own idx`,
the merged memory at any cell `(r, o) ∈ own idx` equals program `idx`'s own final memory. -/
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

/-- Master grid-lifting theorem: per-program `ProgramStructural` at `s`, single-program
write-within for any succeeding run, and pairwise footprint disjointness yield the full
whole-grid `GridStructural` contract (including both `prog_read_locality` and
`merged_read_locality`). -/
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
    (hInBounds : ∀ idx r o, own idx (r, o) → o < alloc r) :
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

/-- Master grid-lifting theorem for indirect-write kernels. -/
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
    (hInBounds : ∀ idx r o, ownMem s.mem idx (r, o) → o < alloc r) :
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
  · intro m F₁ F₂ hL₁ hL₂ idx hAgree hDisjM r o hown
    have h1 := ordinary_observe_of_writeWithin hL₁ (idx := idx) (r := r) (o := o) (fun j hji => by
      have hNotJ : ¬ ownMem s.mem j (r, o) := fun hownJ => hDisj j idx hji (r, o) hownJ hown
      have hW := hWriteAny s j (hL₁.frames j).final rfl rfl (hL₁.frames j).h_exec
      rw [← hW r o hNotJ, BlockState.withGridIndex_mem])
    have h2 := ordinary_observe_of_writeWithin hL₂ (idx := idx) (r := r) (o := o) (fun j hji => by
      have hNotJ : ¬ ownMem m j (r, o) := fun hownJ => hDisjM j hji (r, o) hownJ hown
      have hW := hWriteAny { s with mem := m } j (hL₂.frames j).final rfl rfl (hL₂.frames j).h_exec
      rw [← hW r o hNotJ, BlockState.withGridIndex_mem])
    rw [h1, h2]
    exact hProgLoc m idx (hL₁.frames idx).final (hL₂.frames idx).final
      (hL₁.frames idx).h_exec (hL₂.frames idx).h_exec hAgree r o hown

/-! ### Scatter-store overwrite congruence, write-within, and grid-index helpers -/

/-- Any cell actively written by a masked typed scatter receives identical memory content
regardless of the two states' initial memories. -/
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

/-- Masked typed scatter preserves all registers, pids, undef, and numPids. -/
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

private theorem foldl_writeMemTyped_pids {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool) :
    ∀ (l : List α) (s : BlockState),
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s).pids = s.pids
  | [], _ => rfl
  | hd :: tl, s => by
      rw [List.foldl_cons, foldl_writeMemTyped_pids]
      split
      · exact BlockState.writeMemTyped_pids _ _ _ _ _
      · rfl

/-- Strengthened scatter congruence: if two states agree on `P`, after a masked typed scatter
they agree on `P` union every cell actively written by the scatter. -/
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

/-- Congruence on `List.foldl` when the step function agrees on every list element. -/
private theorem foldl_congr {α β : Type} {f g : β → α → β} {l : List α} {b₁ b₂ : β}
    (hb : b₁ = b₂) (hfg : ∀ b a, a ∈ l → f b a = g b a) :
    l.foldl f b₁ = l.foldl g b₂ := by
  subst hb
  induction l generalizing b₁ with
  | nil => rfl
  | cons a rest ih =>
      simp only [List.foldl_cons]
      rw [hfg b₁ a List.mem_cons_self]
      exact ih (fun b x hx => hfg b x (List.mem_cons_of_mem a hx))

/-- 1D `GridIndex` injectivity from `toPids 0`. -/
private theorem grid1_ext {n : Nat} {i₁ i₂ : GridIndex ⟨[n]⟩}
    (h : i₁.toPids 0 = i₂.toPids 0) : i₁ = i₂ := by
  funext ax
  have hlt : ax.val < 1 := ax.isLt
  have hax : ax = ⟨0, Nat.lt_succ_self 0⟩ := by
    apply Fin.ext; change ax.val = 0; omega
  subst hax
  exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h)

/-- 2D `GridIndex` injectivity from `toPids 0` and `toPids 1`. -/
private theorem grid2_ext {n₀ n₁ : Nat} {i₁ i₂ : GridIndex ⟨[n₀, n₁]⟩}
    (h₀ : i₁.toPids 0 = i₂.toPids 0) (h₁ : i₁.toPids 1 = i₂.toPids 1) : i₁ = i₂ := by
  funext ax
  have hlt : ax.val < 2 := ax.isLt
  match ax with
  | ⟨0, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₀)
  | ⟨1, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₁)

/-- 3D `GridIndex` injectivity from `toPids 0`, `toPids 1`, and `toPids 2`. -/
private theorem grid3_ext {n₀ n₁ n₂ : Nat} {i₁ i₂ : GridIndex ⟨[n₀, n₁, n₂]⟩}
    (h₀ : i₁.toPids 0 = i₂.toPids 0) (h₁ : i₁.toPids 1 = i₂.toPids 1)
    (h₂ : i₁.toPids 2 = i₂.toPids 2) : i₁ = i₂ := by
  funext ax
  have hlt : ax.val < 3 := ax.isLt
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

/-- Generic helper: `Tile.reduceMax` returns `some _` when the reduced axis is nonempty. -/
private theorem reduceMax_some_of_pos {shape : TileShape} (ax : Fin shape.length)
    (keepDims : Bool) (x : Tile .real shape) (h : 0 < TileShape.axisDim shape ax) :
    ∃ v, Tile.reduceMax ax keepDims x = some v := by
  cases keepDims
  · exact ⟨_, by unfold Tile.reduceMax Tile.reduceMaxDrop; exact dif_pos h⟩
  · exact ⟨_, by unfold Tile.reduceMax Tile.reduceMaxKeep; exact dif_pos h⟩

/-- Opaque max reduction along axis `ax` of a nonempty tile (no numerical law exposed). -/
private def opaqueMax {shape : TileShape} (ax : Fin shape.length) (keepDims : Bool)
    (h : 0 < TileShape.axisDim shape ax) (x : Tile .real shape) :
    Tile .real (TileShape.reduceShape shape ax keepDims) :=
  (reduceMax_some_of_pos ax keepDims x h).choose

private theorem reduceMax_eq_opaqueMax {shape : TileShape} (ax : Fin shape.length)
    (keepDims : Bool) (h : 0 < TileShape.axisDim shape ax) (x : Tile .real shape) :
    Tile.reduceMax ax keepDims x = some (opaqueMax ax keepDims h x) :=
  (reduceMax_some_of_pos ax keepDims x h).choose_spec

/-- `stepForRangeIntAux` single-step unfolding when `step ≠ 0` and `cur < stop`. -/
private theorem stepForRangeIntAux_lt {idx : RegName} {cur stop : Int} {step : Nat}
    {body : List Stmt} {s : BlockState} (hne : step ≠ 0) (hlt : cur < stop) :
    stepForRangeIntAux idx cur stop step body s =
      match stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
      | some s' => stepForRangeIntAux idx (cur + step) stop step body s'
      | none => none := by
  conv_lhs => rw [stepForRangeIntAux]
  rw [if_neg hne, if_pos hlt]
  rfl

/-- `stepForRangeIntAux` termination unfolding when `step ≠ 0` and `stop ≤ cur`. -/
private theorem stepForRangeIntAux_ge {idx : RegName} {cur stop : Int} {step : Nat}
    {body : List Stmt} {s : BlockState} (hne : step ≠ 0) (hge : stop ≤ cur) :
    stepForRangeIntAux idx cur stop step body s = some s := by
  conv_lhs => rw [stepForRangeIntAux]
  rw [if_neg hne, if_neg (Int.not_lt.mpr hge)]

/-- `stepForRangeAux` single-step unfolding when `step ≠ 0` and `cur < stop`. -/
private theorem stepForRangeAux_lt {idx : RegName} {cur stop step : Nat}
    {body : List Stmt} {s : BlockState} (hne : step ≠ 0) (hlt : cur < stop) :
    stepForRangeAux idx cur stop step body s =
      match stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | some s' => stepForRangeAux idx (cur + step) stop step body s'
      | none => none := by
  conv_lhs => rw [stepForRangeAux]
  rw [if_neg hne, if_pos hlt]
  rfl

/-- `stepForRangeAux` termination unfolding when `step ≠ 0` and `stop ≤ cur`. -/
private theorem stepForRangeAux_ge {idx : RegName} {cur stop step : Nat}
    {body : List Stmt} {s : BlockState} (hne : step ≠ 0) (hge : stop ≤ cur) :
    stepForRangeAux idx cur stop step body s = some s := by
  conv_lhs => rw [stepForRangeAux]
  rw [if_neg hne, if_neg (Nat.not_lt.mpr hge)]

/-- `Tile.ext` helper. -/
private theorem tile_ext {dt : TileDType} {sh : TileShape} {a b : Tile dt sh}
    (h : ∀ i, a.data i = b.data i) : a = b := by
  cases a; cases b; congr 1; funext i; exact h i

/-- `BlockState.AgreeOn` decomposes `s₂` as `{ s₁ with mem := s₂.mem }`. -/
private theorem agreeOn_eq_with_mem {P : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (h : s₁.AgreeOn P s₂) : s₂ = { s₁ with mem := s₂.mem } := by
  cases s₁; cases s₂
  obtain ⟨_, rfl, rfl, rfl, rfl⟩ := h
  rfl

/-- `AgreeOn` weakens along implication of predicates. -/
private theorem agreeOn_mono {P Q : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (h : s₁.AgreeOn P s₂) (himp : ∀ r o, Q r o → P r o) : s₁.AgreeOn Q s₂ :=
  ⟨fun r o hQ => h.mem (himp r o hQ), h.regs, h.pids, h.undef, h.numPids⟩

/-- Helper: `stepStmts` on a `forRangeInt` whose bounds evaluate cleanly. -/
private theorem stepStmt_forRangeInt_eq {idx : RegName} {lo hi : Op .int []} {step : Op .nat []}
    {body : List Stmt} {s : BlockState} {loV hiV : Int} {stepV : Nat}
    (hlo : evalOp lo s = some (Tile.scalar loV))
    (hhi : evalOp hi s = some (Tile.scalar hiV))
    (hst : evalOp step s = some (Tile.scalar stepV)) :
    stepStmt (.forRangeInt idx lo hi step body) s =
      stepForRangeIntAux idx loV hiV stepV body s := by
  simp only [stepStmt, hlo, hhi, hst]; rfl

/-- Helper: `stepStmts` on a `forRange` statement. -/
private theorem stepStmt_forRange_eq {idx : RegName} {lo hi step : Nat}
    {body : List Stmt} {s : BlockState} :
    stepStmt (.forRange idx lo hi step body) s =
      stepForRangeAux idx lo hi step body s := by
  rw [stepStmt]

/-- Helper: `stepStmt` on an `ifThenElse` whose condition evaluates cleanly. -/
private theorem stepStmt_ifThenElse_eq {cond : Op .bool []} {tb eb : List Stmt}
    {s : BlockState} {b : Bool} (hc : evalOp cond s = some (Tile.scalar b)) :
    stepStmt (.ifThenElse cond tb eb) s =
      if b then stepStmts tb s else stepStmts eb s := by
  simp only [stepStmt, hc]; rfl

/-- Helper: `stepStmt` on an `ifThen` whose condition evaluates cleanly. -/
private theorem stepStmt_ifThen_eq {cond : Op .bool []} {tb : List Stmt}
    {s : BlockState} {b : Bool} (hc : evalOp cond s = some (Tile.scalar b)) :
    stepStmt (.ifThen cond tb) s =
      if b then stepStmts tb s else some s := by
  simp only [stepStmt, hc]; rfl

/-- Load-agreement helper for `.region` + `.mask`. -/
private theorem evalOp_load_region_mask_agree {dt : TileDType} {sh : TileShape}
    {r : Region dt} {off : Op .nat sh} {m : Op .bool sh} {pad : PaddingOption}
    {s₁ s₂ : BlockState} {ov : Tile .nat sh} {mv : Tile .bool sh}
    (ho1 : evalOp off s₁ = some ov) (ho2 : evalOp off s₂ = some ov)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (hundef : s₁.undef = s₂.undef)
    (hmem : ∀ i, mv.data i = true → s₁.mem (Region.cast r) (ov.data i) = s₂.mem (Region.cast r) (ov.data i)) :
    ∃ v, evalOp (.load dt (.region r off) (.mask m) pad) s₁ = some v ∧
         evalOp (.load dt (.region r off) (.mask m) pad) s₂ = some v := by
  have hEq : evalOp (.load dt (.region r off) (.mask m) pad) s₁ =
      evalOp (.load dt (.region r off) (.mask m) pad) s₂ := by
    simp only [evalOp, ho1, ho2, hm1, hm2, Bind.bind, Option.bind, Option.some.injEq]
    apply tile_ext; intro i
    dsimp only
    by_cases ha : mv.data i = true
    · simp only [ha, ↓reduceIte, BlockState.readMemValue_congr dt (hmem i ha)]
    · simp only [ha, Bool.false_eq_true, ↓reduceIte, hundef]
  have hSome : (evalOp (.load dt (.region r off) (.mask m) pad) s₁).isSome := by
    simp only [evalOp, ho1, hm1, Bind.bind, Option.bind, Option.isSome_some]
  cases h1 : evalOp (.load dt (.region r off) (.mask m) pad) s₁ with
  | none => simp [h1] at hSome
  | some v => exact ⟨v, rfl, hEq.symm.trans h1⟩

/-- Load-agreement helper for `.ptr` + `.none`. -/
private theorem evalOp_load_ptr_none_agree {dt : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {pad : PaddingOption}
    {s₁ s₂ : BlockState} {pv : Tile .ptr sh}
    (hp1 : evalOp ptr s₁ = some pv) (hp2 : evalOp ptr s₂ = some pv)
    (hmem : ∀ i, s₁.mem (pv.data i).1 (pv.data i).2 = s₂.mem (pv.data i).1 (pv.data i).2) :
    ∃ v, evalOp (.load dt (.ptr ptr) .none pad) s₁ = some v ∧
         evalOp (.load dt (.ptr ptr) .none pad) s₂ = some v := by
  have h1 : evalOp (.load dt (.ptr ptr) .none pad) s₁ =
      some ⟨fun i => s₁.readMemValue dt (pv.data i).1 (pv.data i).2⟩ := by
    simp only [evalOp, hp1, Bind.bind, Option.bind]; rfl
  refine ⟨_, h1, ?_⟩
  simp only [evalOp, hp2, Bind.bind, Option.bind, Option.some.injEq]
  apply tile_ext; intro i
  simp only [↓reduceIte, BlockState.readMemValue_congr dt (hmem i)]

/-- Load-agreement helper for `.ptr` + `.mask`. -/
private theorem evalOp_load_ptr_mask_agree {dt : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {m : Op .bool sh} {pad : PaddingOption}
    {s₁ s₂ : BlockState} {pv : Tile .ptr sh} {mv : Tile .bool sh}
    (hp1 : evalOp ptr s₁ = some pv) (hp2 : evalOp ptr s₂ = some pv)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (hundef : s₁.undef = s₂.undef)
    (hmem : ∀ i, mv.data i = true → s₁.mem (pv.data i).1 (pv.data i).2 = s₂.mem (pv.data i).1 (pv.data i).2) :
    ∃ v, evalOp (.load dt (.ptr ptr) (.mask m) pad) s₁ = some v ∧
         evalOp (.load dt (.ptr ptr) (.mask m) pad) s₂ = some v := by
  have hEq : evalOp (.load dt (.ptr ptr) (.mask m) pad) s₁ =
      evalOp (.load dt (.ptr ptr) (.mask m) pad) s₂ := by
    simp only [evalOp, hp1, hp2, hm1, hm2, Bind.bind, Option.bind, Option.some.injEq]
    apply tile_ext; intro i
    dsimp only
    by_cases ha : mv.data i = true
    · simp only [ha, ↓reduceIte, BlockState.readMemValue_congr dt (hmem i ha)]
    · simp only [ha, Bool.false_eq_true, ↓reduceIte, hundef]
  have hSome : (evalOp (.load dt (.ptr ptr) (.mask m) pad) s₁).isSome := by
    simp only [evalOp, hp1, hm1, Bind.bind, Option.bind, Option.isSome_some]
  cases h1 : evalOp (.load dt (.ptr ptr) (.mask m) pad) s₁ with
  | none => simp [h1] at hSome
  | some v => exact ⟨v, rfl, hEq.symm.trans h1⟩

/-- Load-agreement helper for `.ptr` + `.maskOther`. -/
private theorem evalOp_load_ptr_maskOther_agree {dt : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {m : Op .bool sh} {oth : Op dt sh} {pad : PaddingOption}
    {s₁ s₂ : BlockState} {pv : Tile .ptr sh} {mv : Tile .bool sh} {ov : Tile dt sh}
    (hp1 : evalOp ptr s₁ = some pv) (hp2 : evalOp ptr s₂ = some pv)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (ho1 : evalOp oth s₁ = some ov) (ho2 : evalOp oth s₂ = some ov)
    (hmem : ∀ i, mv.data i = true → s₁.mem (pv.data i).1 (pv.data i).2 = s₂.mem (pv.data i).1 (pv.data i).2) :
    ∃ v, evalOp (.load dt (.ptr ptr) (.maskOther m oth) pad) s₁ = some v ∧
         evalOp (.load dt (.ptr ptr) (.maskOther m oth) pad) s₂ = some v := by
  have h1 : evalOp (.load dt (.ptr ptr) (.maskOther m oth) pad) s₁ =
      some ⟨fun i => if mv.data i then s₁.readMemValue dt (pv.data i).1 (pv.data i).2 else ov.data i⟩ := by
    simp only [evalOp, hp1, hm1, ho1, Bind.bind, Option.bind]; rfl
  refine ⟨_, h1, ?_⟩
  simp only [evalOp, hp2, hm2, ho2, Bind.bind, Option.bind, Option.some.injEq]
  apply tile_ext; intro i
  dsimp only
  by_cases ha : mv.data i = true
  · simp only [ha, ↓reduceIte, BlockState.readMemValue_congr dt (hmem i ha)]
  · simp only [ha, Bool.false_eq_true, ↓reduceIte]

/-- Masked pointer-store step lemma: executes identically on agreeing states, stays within `own`,
preserves `regs`, and extends `AgreeOn P` with every cell actively written by the store. -/
private theorem stepStmt_store_ptr_mask_agree {dt : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {val : Op dt sh} {m : Op .bool sh}
    {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : BlockState} {pv : Tile .ptr sh} {vv : Tile dt sh} {mv : Tile .bool sh}
    (hAg : s₁.AgreeOn P s₂)
    (hv1 : evalOp val s₁ = some vv) (hv2 : evalOp val s₂ = some vv)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (hp1 : evalOp ptr s₁ = some pv) (hp2 : evalOp ptr s₂ = some pv)
    (hOwn : ∀ i, mv.data i = true → own (pv.data i)) :
    ∃ s₁' s₂',
      stepStmt (.store dt sh (.ptr ptr) val (.mask m)) s₁ = some s₁' ∧
      stepStmt (.store dt sh (.ptr ptr) val (.mask m)) s₂ = some s₂' ∧
      BlockState.WriteWithin own s₁ s₁' ∧
      BlockState.WriteWithin own s₂ s₂' ∧
      s₁'.regs = s₁.regs ∧
      s₁'.AgreeOn (fun r o => P r o ∨ ∃ i : TileIndex sh, mv.data i = true ∧ pv.data i = (r, o)) s₂' := by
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

/-- Unmasked pointer-store step lemma: executes identically on agreeing states, stays within `own`,
preserves `regs`, and extends `AgreeOn P` with every cell written by the store. -/
private theorem stepStmt_store_ptr_none_agree {dt : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {val : Op dt sh}
    {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : BlockState} {pv : Tile .ptr sh} {vv : Tile dt sh}
    (hAg : s₁.AgreeOn P s₂)
    (hv1 : evalOp val s₁ = some vv) (hv2 : evalOp val s₂ = some vv)
    (hp1 : evalOp ptr s₁ = some pv) (hp2 : evalOp ptr s₂ = some pv)
    (hOwn : ∀ i, own (pv.data i)) :
    ∃ s₁' s₂',
      stepStmt (.store dt sh (.ptr ptr) val .none) s₁ = some s₁' ∧
      stepStmt (.store dt sh (.ptr ptr) val .none) s₂ = some s₂' ∧
      BlockState.WriteWithin own s₁ s₁' ∧
      BlockState.WriteWithin own s₂ s₂' ∧
      s₁'.regs = s₁.regs ∧
      s₁'.AgreeOn (fun r o => P r o ∨ ∃ i : TileIndex sh, pv.data i = (r, o)) s₂' := by
  have h1 : stepStmt (.store dt sh (.ptr ptr) val .none) s₁ =
      some ((TileShape.allIndices sh).foldl
        (fun acc i => if true then acc.writeMemTyped dt (pv.data i).1 (pv.data i).2 (vv.data i) else acc) s₁) := by
    simp only [stepStmt, hv1, hp1]; rfl
  have h2 : stepStmt (.store dt sh (.ptr ptr) val .none) s₂ =
      some ((TileShape.allIndices sh).foldl
        (fun acc i => if true then acc.writeMemTyped dt (pv.data i).1 (pv.data i).2 (vv.data i) else acc) s₂) := by
    simp only [stepStmt, hv2, hp2]; rfl
  refine ⟨_, _, h1, h2, ?_, ?_, foldl_writeMemTyped_regs dt _ _ _ _ _ s₁, ?_⟩
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := own) dt
      (fun i => (pv.data i).1) (fun i => (pv.data i).2) (fun i => vv.data i) (fun _ => true)
      (TileShape.allIndices sh) s₁ (fun i _ _ => hOwn i)
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := own) dt
      (fun i => (pv.data i).1) (fun i => (pv.data i).2) (fun i => vv.data i) (fun _ => true)
      (TileShape.allIndices sh) s₂ (fun i _ _ => hOwn i)
  · have hU := foldl_writeMemTyped_agreeOn_union dt
      (fun i => (pv.data i).1) (fun i => (pv.data i).2) (fun i => vv.data i) (fun _ => true)
      P (TileShape.allIndices sh) s₁ s₂ hAg
    refine agreeOn_mono hU fun r o h => ?_
    rcases h with hP | ⟨i, hpi⟩
    · exact Or.inl hP
    · exact Or.inr ⟨i, TileShape.mem_allIndices sh i, rfl, congrArg Prod.fst hpi, congrArg Prod.snd hpi⟩

/-- Masked region-store step lemma: executes identically on agreeing states, stays within `own`,
and extends `AgreeOn P` with every cell actively written by the store. -/
private theorem stepStmt_store_region_mask_agree {dt : TileDType} {sh : TileShape}
    {reg : Region dt} {off : Op .nat sh} {val : Op dt sh} {m : Op .bool sh}
    {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : BlockState} {ov : Tile .nat sh} {vv : Tile dt sh} {mv : Tile .bool sh}
    (hAg : s₁.AgreeOn P s₂)
    (hv1 : evalOp val s₁ = some vv) (hv2 : evalOp val s₂ = some vv)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (ho1 : evalOp off s₁ = some ov) (ho2 : evalOp off s₂ = some ov)
    (hOwn : ∀ i, mv.data i = true → own (Region.cast reg, ov.data i)) :
    ∃ s₁' s₂',
      stepStmt (.store dt sh (.region reg off) val (.mask m)) s₁ = some s₁' ∧
      stepStmt (.store dt sh (.region reg off) val (.mask m)) s₂ = some s₂' ∧
      BlockState.WriteWithin own s₁ s₁' ∧
      BlockState.WriteWithin own s₂ s₂' ∧
      s₁'.AgreeOn (fun r o => P r o ∨ ∃ i : TileIndex sh, mv.data i = true ∧ r = Region.cast reg ∧ o = ov.data i) s₂' := by
  have h1 : stepStmt (.store dt sh (.region reg off) val (.mask m)) s₁ =
      some ((TileShape.allIndices sh).foldl
        (fun acc i => if mv.data i then acc.writeMemTyped dt (Region.cast reg) (ov.data i) (vv.data i) else acc) s₁) := by
    simp only [stepStmt, hv1, hm1, ho1]; rfl
  have h2 : stepStmt (.store dt sh (.region reg off) val (.mask m)) s₂ =
      some ((TileShape.allIndices sh).foldl
        (fun acc i => if mv.data i then acc.writeMemTyped dt (Region.cast reg) (ov.data i) (vv.data i) else acc) s₂) := by
    simp only [stepStmt, hv2, hm2, ho2]; rfl
  refine ⟨_, _, h1, h2, ?_, ?_, ?_⟩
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
    rcases h with hP | ⟨i, ha, hr, ho⟩
    · exact Or.inl hP
    · exact Or.inr ⟨i, TileShape.mem_allIndices sh i, ha, hr.symm, ho.symm⟩

/-- For any memory-free expression (`e.SafeAt (fun _ => 0) s₁`), evaluation is identical
on any two states agreeing on ANY predicate `P`. -/
private theorem evalOp_pure_eq {P : RegionName → Nat → Prop} {d : TileDType} {sh : TileShape}
    (e : Op d sh) {s₁ s₂ : BlockState} (hAg : s₁.AgreeOn P s₂)
    (hSafe : e.SafeAt (fun _ => 0) s₁ := by simp [Op.SafeAt]) :
    evalOp e s₁ = evalOp e s₂ :=
  evalOp_agreeOn (fun _ => 0) e s₁ s₂
    (agreeOn_mono hAg (fun _ _ h => absurd h (Nat.not_lt_zero _))) hSafe

/-- Pure assignment lockstep: if `evalOp e s₁ = some v` and `e` touches no memory, then
assigning `name := e` steps both `s₁` and `s₂` with the same `v` and preserves `AgreeOn P`. -/
private theorem stepStmt_pureAssign_agree {P : RegionName → Nat → Prop} {d : TileDType} {sh : TileShape}
    (name : RegName) (e : Op d sh) {s₁ s₂ : BlockState} {v : Tile d sh}
    (hAg : s₁.AgreeOn P s₂) (h1 : evalOp e s₁ = some v)
    (hSafe : e.SafeAt (fun _ => 0) s₁ := by simp [Op.SafeAt]) :
    stepStmt (.assign d sh name e) s₁ = some (s₁.setReg name d sh v) ∧
    stepStmt (.assign d sh name e) s₂ = some (s₂.setReg name d sh v) ∧
    (s₁.setReg name d sh v).AgreeOn P (s₂.setReg name d sh v) := by
  have h2 : evalOp e s₂ = some v := (evalOp_pure_eq e hAg hSafe).symm.trans h1
  exact ⟨by simp [stepStmt, h1], by simp [stepStmt, h2], hAg.setReg name d sh v⟩

/-- Pure statement-list lockstep: if every statement in `sts` is trace-safe under empty bounds
(no memory reads/writes), stepping `sts` from `s₁` to `u₁` with `u₁.mem = s₁.mem` steps `s₂`
to `{ u₁ with mem := s₂.mem }` preserving `AgreeOn P`. -/
private theorem stepStmts_pure_agree {P : RegionName → Nat → Prop}
    (sts : List Stmt) {s₁ s₂ u₁ : BlockState}
    (hAg : s₁.AgreeOn P s₂) (h1 : stepStmts sts s₁ = some u₁)
    (hSafe : Stmt.TraceSafeList (fun _ => 0) sts s₁)
    (hMem : u₁.mem = s₁.mem)
    (hMem2 : ∀ u₂, stepStmts sts s₂ = some u₂ → u₂.mem = s₂.mem) :
    ∃ u₂, stepStmts sts s₂ = some u₂ ∧ u₁.AgreeOn P u₂ ∧ u₂.mem = s₂.mem := by
  have hRel := stepStmts_agreeOn (fun _ => 0) sts s₁ s₂ hSafe
    (agreeOn_mono hAg (fun _ _ h => absurd h (Nat.not_lt_zero _)))
  rw [h1] at hRel
  cases h2 : stepStmts sts s₂ with
  | none => rw [h2] at hRel; cases hRel
  | some u₂ =>
    rw [h2] at hRel
    cases hRel with
    | some hAgEmpty =>
      have hm2 := hMem2 u₂ h2
      refine ⟨u₂, rfl, ⟨fun r o hP => ?_, hAgEmpty.regs, hAgEmpty.pids, hAgEmpty.undef, hAgEmpty.numPids⟩, hm2⟩
      rw [hMem, hm2]; exact hAg.mem hP

@[local simp] private theorem evalOp_constInt_local (n : Int) (s : BlockState) :
    evalOp (.constInt n) s = some (Tile.scalar n) := by rw [evalOp]

private theorem evalOp_expandDim_eq {d : TileDType} {sh : TileShape}
    (ax : Fin (sh.length + 1)) (e : Op d sh) (s : BlockState) {v : Tile d sh}
    (h : evalOp e s = some v) :
    evalOp (.expandDim ax e) s = some (Tile.expandDim ax v) := by
  rw [evalOp]; simp [h]

@[local simp] private theorem evalOp_broadcast_local {d : TileDType} {sh : TileShape}
    (e : Op d []) (s : BlockState) :
    evalOp (.broadcast e sh) s = (evalOp e s).bind (fun v => some ⟨fun _ => v.data PUnit.unit⟩) := by
  rw [evalOp]; rfl

private theorem safeAt_reduceMax_intro {sh : TileShape} {ax : Fin sh.length} {kd : Bool}
    {e : Op .real sh} {b : RegionBounds} {s : BlockState} (h : e.SafeAt b s) :
    (Op.reduceMax ax kd e).SafeAt b s := by rw [Op.SafeAt]; exact h

private theorem safeAt_reduceSum_intro {sh : TileShape} {ax : Fin sh.length} {kd : Bool}
    {e : Op .real sh} {b : RegionBounds} {s : BlockState} (h : e.SafeAt b s) :
    (Op.reduceSum ax kd e).SafeAt b s := by rw [Op.SafeAt]; exact h

private theorem safeAt_maximumFloat_intro {d : FloatDType} {a b_sh out : TileShape}
    {bc : Broadcast a b_sh out} {x : Op d.toTileDType a} {y : Op d.toTileDType b_sh}
    {b : RegionBounds} {s : BlockState} (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.maximumFloat d bc x y).SafeAt b s := by rw [Op.SafeAt]; exact ⟨hx, hy⟩

private theorem safeAt_withPrecision_intro {d : FloatDType} {sh : TileShape}
    {p : IndexComputePrecision} {e : Op d.toTileDType sh} {b : RegionBounds} {s : BlockState}
    (h : e.SafeAt b s) : (Op.withPrecision d p e).SafeAt b s := by rw [Op.SafeAt]; exact h

private theorem safeAt_castFloat_intro {src dst : FloatDType} {sh : TileShape}
    {e : Op src.toTileDType sh} {b : RegionBounds} {s : BlockState}
    (h : e.SafeAt b s) : (Op.castFloat src dst e).SafeAt b s := by rw [Op.SafeAt]; exact h

private theorem safeAt_expandDim_intro {d : TileDType} {sh : TileShape}
    {ax : Fin (sh.length + 1)} {e : Op d sh} {b : RegionBounds} {s : BlockState}
    (h : e.SafeAt b s) : (Op.expandDim ax e).SafeAt b s := by rw [Op.SafeAt]; exact h

private theorem safeAt_remap_intro {d : TileDType} {sh dst : TileShape}
    {f : TileIndex dst → TileIndex sh} {e : Op d sh} {b : RegionBounds} {s : BlockState}
    (h : e.SafeAt b s) : (Op.remap dst f e).SafeAt b s := by rw [Op.SafeAt]; exact h

private theorem safeAt_dotTyped_intro {da db dc : FloatDType} {batch : TileShape} {M K N : Nat}
    {x : Op da.toTileDType (batch ++ [M, K])} {y : Op db.toTileDType (batch ++ [K, N])}
    {opts : DotOptions} {b : RegionBounds} {s : BlockState}
    (hx : x.SafeAt b s) (hy : y.SafeAt b s) :
    (Op.dotTyped da db dc x y opts).SafeAt b s := by rw [Op.SafeAt]; exact ⟨hx, hy⟩

private theorem safeAt_exp2_intro {sh : TileShape} {e : Op .real sh} {b : RegionBounds} {s : BlockState}
    (h : e.SafeAt b s) : (Op.exp2 e).SafeAt b s := by rw [Op.SafeAt]; exact h

private theorem safeAt_add_intro {d : TileDType} {nd : NumericDType d} {a b_sh out : TileShape} {bc : Broadcast a b_sh out}
    {x : Op d a} {y : Op d b_sh} {b : RegionBounds} {s : BlockState}
    (hx : x.SafeAt b s) (hy : y.SafeAt b s) : (Op.add nd bc x y).SafeAt b s := by rw [Op.SafeAt]; exact ⟨hx, hy⟩

private theorem safeAt_sub_intro {d : TileDType} {nd : NumericDType d} {a b_sh out : TileShape} {bc : Broadcast a b_sh out}
    {x : Op d a} {y : Op d b_sh} {b : RegionBounds} {s : BlockState}
    (hx : x.SafeAt b s) (hy : y.SafeAt b s) : (Op.sub nd bc x y).SafeAt b s := by rw [Op.SafeAt]; exact ⟨hx, hy⟩

private theorem safeAt_mul_intro {d : TileDType} {nd : NumericDType d} {a b_sh out : TileShape} {bc : Broadcast a b_sh out}
    {x : Op d a} {y : Op d b_sh} {b : RegionBounds} {s : BlockState}
    (hx : x.SafeAt b s) (hy : y.SafeAt b s) : (Op.mul nd bc x y).SafeAt b s := by rw [Op.SafeAt]; exact ⟨hx, hy⟩

private theorem safeAt_negFloat_intro {d : FloatDType} {sh : TileShape}
    {e : Op d.toTileDType sh} {b : RegionBounds} {s : BlockState}
    (h : e.SafeAt b s) : (Op.negFloat d e).SafeAt b s := by rw [Op.SafeAt]; exact h

private theorem safeAt_full_intro {d : TileDType} {sh : TileShape}
    {e : Op d []} {b : RegionBounds} {s : BlockState}
    (h : e.SafeAt b s) : (Op.full sh e).SafeAt b s := by rw [Op.SafeAt]; exact h

local syntax "solve_safeAt" : tactic
local macro_rules
  | `(tactic| solve_safeAt) => `(tactic|
      (try dsimp only [FloatDType.toTileDType, List.nil_append]) <;>
      first
      | exact True.intro
      | (simp only [Op.SafeAt]; exact True.intro)
      | (constructor <;> solve_safeAt)
      | (apply safeAt_reduceMax_intro; solve_safeAt)
      | (apply safeAt_reduceSum_intro; solve_safeAt)
      | (apply safeAt_maximumFloat_intro <;> solve_safeAt)
      | (apply safeAt_withPrecision_intro; solve_safeAt)
      | (apply safeAt_castFloat_intro; solve_safeAt)
      | (apply safeAt_expandDim_intro; solve_safeAt)
      | (apply safeAt_remap_intro; solve_safeAt)
      | (apply safeAt_dotTyped_intro <;> solve_safeAt)
      | (apply safeAt_exp2_intro; solve_safeAt)
      | (apply safeAt_negFloat_intro; solve_safeAt)
      | (apply safeAt_full_intro; solve_safeAt)
      | (rw [Op.SafeAt]; solve_safeAt))

/-- Opaque pure assignment lockstep: when `e` touches no memory and evaluates to some value `v`
in `s₁`, assigning `name := e` steps both `s₁` and `s₂` with the same opaque `v`. -/
private theorem stepStmt_assign_opaque_agree {P : RegionName → Nat → Prop} {d : TileDType} {sh : TileShape}
    (name : RegName) (e : Op d sh) {s₁ s₂ : BlockState}
    (hAg : s₁.AgreeOn P s₂) (h1 : ∃ v, evalOp e s₁ = some v)
    (hSafe : e.SafeAt (fun _ => 0) s₁ := by solve_safeAt) :
    ∃ v,
      stepStmt (.assign d sh name e) s₁ = some (s₁.setReg name d sh v) ∧
      stepStmt (.assign d sh name e) s₂ = some (s₂.setReg name d sh v) ∧
      (s₁.setReg name d sh v).AgreeOn P (s₂.setReg name d sh v) := by
  obtain ⟨v, hv⟩ := h1
  exact ⟨v, stepStmt_pureAssign_agree name e hAg hv hSafe⟩

/-- Opaque-existence combinators for total pure expressions so FP arithmetic never needs manual value unfolding. -/
private theorem evalOp_ex_const {c : ℝ} {s : BlockState} :
    ∃ v, evalOp (.const c) s = some v :=
  ⟨Tile.scalar (some c), by simp⟩

private theorem evalOp_ex_negInf {s : BlockState} :
    ∃ v, evalOp .negInf s = some v :=
  ⟨Tile.scalar none, by simp⟩

private theorem evalOp_ex_add {d sh₁ sh₂ sh} {h : NumericDType d} {bc : Broadcast sh₁ sh₂ sh}
    {a : Op d sh₁} {b : Op d sh₂} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) (hb : ∃ v, evalOp b s = some v) :
    ∃ v, evalOp (.add h bc a b) s = some v := by
  obtain ⟨va, hva⟩ := ha; obtain ⟨vb, hvb⟩ := hb
  exact ⟨_, by unfold evalOp; simp [hva, hvb]; rfl⟩

private theorem evalOp_ex_sub {d sh₁ sh₂ sh} {h : NumericDType d} {bc : Broadcast sh₁ sh₂ sh}
    {a : Op d sh₁} {b : Op d sh₂} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) (hb : ∃ v, evalOp b s = some v) :
    ∃ v, evalOp (.sub h bc a b) s = some v := by
  obtain ⟨va, hva⟩ := ha; obtain ⟨vb, hvb⟩ := hb
  exact ⟨_, by unfold evalOp; simp [hva, hvb]; rfl⟩

private theorem evalOp_ex_mul {d sh₁ sh₂ sh} {h : NumericDType d} {bc : Broadcast sh₁ sh₂ sh}
    {a : Op d sh₁} {b : Op d sh₂} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) (hb : ∃ v, evalOp b s = some v) :
    ∃ v, evalOp (.mul h bc a b) s = some v := by
  obtain ⟨va, hva⟩ := ha; obtain ⟨vb, hvb⟩ := hb
  exact ⟨_, by unfold evalOp; simp [hva, hvb]; rfl⟩

private theorem evalOp_ex_div {d sh₁ sh₂ sh} {h : NumericDType d} {bc : Broadcast sh₁ sh₂ sh}
    {a : Op d sh₁} {b : Op d sh₂} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) (hb : ∃ v, evalOp b s = some v) :
    ∃ v, evalOp (.div h bc a b) s = some v := by
  obtain ⟨va, hva⟩ := ha; obtain ⟨vb, hvb⟩ := hb
  exact ⟨_, by unfold evalOp; simp [hva, hvb]; rfl⟩

private theorem evalOp_ex_exp {sh} {a : Op .real sh} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) : ∃ v, evalOp (.exp a) s = some v := by
  obtain ⟨va, hva⟩ := ha; exact ⟨_, by unfold evalOp; simp [hva]; rfl⟩

private theorem evalOp_ex_exp2 {sh} {a : Op .real sh} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) : ∃ v, evalOp (.exp2 a) s = some v := by
  obtain ⟨va, hva⟩ := ha; exact ⟨_, by unfold evalOp; simp [hva]; rfl⟩

private theorem evalOp_ex_log {sh} {a : Op .real sh} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) : ∃ v, evalOp (.log a) s = some v := by
  obtain ⟨va, hva⟩ := ha; exact ⟨_, by unfold evalOp; simp [hva]; rfl⟩

private theorem evalOp_ex_negFloat {d : FloatDType} {sh} {a : Op d.toTileDType sh} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) : ∃ v, evalOp (.negFloat d a) s = some v := by
  obtain ⟨va, hva⟩ := ha; exact ⟨_, by unfold evalOp; simp [hva]; rfl⟩

private theorem evalOp_ex_castFloat {src dst : FloatDType} {sh} {a : Op src.toTileDType sh} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) : ∃ v, evalOp (.castFloat src dst a) s = some v := by
  obtain ⟨va, hva⟩ := ha; exact ⟨_, by unfold evalOp; simp [hva]; rfl⟩

private theorem evalOp_ex_maximumFloat {d : FloatDType} {sh₁ sh₂ sh} {bc : Broadcast sh₁ sh₂ sh}
    {a : Op d.toTileDType sh₁} {b : Op d.toTileDType sh₂} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) (hb : ∃ v, evalOp b s = some v) :
    ∃ v, evalOp (.maximumFloat d bc a b) s = some v := by
  obtain ⟨va, hva⟩ := ha; obtain ⟨vb, hvb⟩ := hb
  exact ⟨_, by unfold evalOp; simp [hva, hvb]; rfl⟩

private theorem evalOp_ex_where {d sh} {c : Op .bool sh} {a b : Op d sh} {s : BlockState}
    (hc : ∃ v, evalOp c s = some v) (ha : ∃ v, evalOp a s = some v) (hb : ∃ v, evalOp b s = some v) :
    ∃ v, evalOp (.where c a b) s = some v := by
  obtain ⟨vc, hvc⟩ := hc; obtain ⟨va, hva⟩ := ha; obtain ⟨vb, hvb⟩ := hb
  exact ⟨_, by unfold evalOp; simp [hvc, hva, hvb]; rfl⟩

private theorem evalOp_ex_eq {d sh₁ sh₂ sh} {h : ComparableDType d} {bc : Broadcast sh₁ sh₂ sh}
    {a : Op d sh₁} {b : Op d sh₂} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) (hb : ∃ v, evalOp b s = some v) :
    ∃ v, evalOp (.eq h bc a b) s = some v := by
  obtain ⟨va, hva⟩ := ha; obtain ⟨vb, hvb⟩ := hb
  exact ⟨_, by unfold evalOp; simp [hva, hvb]; rfl⟩

private theorem evalOp_ex_reduceSum {sh} (ax : Fin sh.length) (kd : Bool)
    {a : Op .real sh} {s : BlockState} (ha : ∃ v, evalOp a s = some v) :
    ∃ v, evalOp (.reduceSum ax kd a) s = some v := by
  obtain ⟨va, hva⟩ := ha; exact ⟨_, by unfold evalOp; simp [hva]; rfl⟩

private theorem evalOp_ex_reduceMax {sh} (ax : Fin sh.length) (kd : Bool)
    (hpos : 0 < TileShape.axisDim sh ax) {a : Op .real sh} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) :
    ∃ v, evalOp (.reduceMax ax kd a) s = some v := by
  obtain ⟨va, hva⟩ := ha
  obtain ⟨vm, hvm⟩ := reduceMax_some_of_pos ax kd va hpos
  exact ⟨vm, by unfold evalOp; simp [hva, hvm]⟩

private theorem evalOp_ex_expandDim {d sh} (ax : Fin (sh.length + 1)) {a : Op d sh} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) : ∃ v, evalOp (.expandDim ax a) s = some v := by
  obtain ⟨va, hva⟩ := ha; exact ⟨_, by unfold evalOp; simp [hva]; rfl⟩

private theorem evalOp_ex_dot {batch : TileShape} {M K N : Nat} {opts : DotOptions}
    {a : Op .real (batch ++ [M, K])} {b : Op .real (batch ++ [K, N])} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) (hb : ∃ v, evalOp b s = some v) :
    ∃ v, evalOp (.dot a b opts) s = some v := by
  obtain ⟨va, hva⟩ := ha; obtain ⟨vb, hvb⟩ := hb
  exact ⟨_, by unfold evalOp; simp [hva, hvb]; rfl⟩

private theorem evalOp_ex_dotTyped {left right out : FloatDType} {batch : TileShape} {M K N : Nat} {opts : DotOptions}
    {a : Op left.toTileDType (batch ++ [M, K])} {b : Op right.toTileDType (batch ++ [K, N])} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) (hb : ∃ v, evalOp b s = some v) :
    ∃ v, evalOp (.dotTyped left right out a b opts) s = some v := by
  obtain ⟨va, hva⟩ := ha; obtain ⟨vb, hvb⟩ := hb
  exact ⟨_, by unfold evalOp; simp [hva, hvb]; rfl⟩

private theorem evalOp_ex_broadcast {d} (sh : TileShape) {a : Op d []} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) : ∃ v, evalOp (.broadcast a sh) s = some v := by
  obtain ⟨va, hva⟩ := ha; exact ⟨_, by unfold evalOp; simp [hva]; rfl⟩

private theorem evalOp_ex_full {d} (sh : TileShape) {a : Op d []} {s : BlockState}
    (ha : ∃ v, evalOp a s = some v) : ∃ v, evalOp (.full sh a) s = some v := by
  obtain ⟨va, hva⟩ := ha; exact ⟨_, by unfold evalOp; simp [hva]; rfl⟩

/-- Unmasked region-load evaluation helper. -/
private theorem evalOp_load_region_none_eq {dt : TileDType} {sh : TileShape}
    {reg : Region dt} {off : Op .nat sh} {pad : PaddingOption} {s : BlockState} {ov : Tile .nat sh}
    (ho : evalOp off s = some ov) :
    evalOp (.load dt (.region reg off) .none pad) s =
      some ⟨fun i => s.readMemValue dt (Region.cast reg) (ov.data i)⟩ := by
  simp only [evalOp, ho, Bind.bind, Option.bind, ↓reduceIte]

/-- Masked region-load (`maskOther`) lockstep evaluation with exact value formula. -/
private theorem evalOp_load_region_maskOther_agree {dt : TileDType} {sh : TileShape}
    {reg : Region dt} {off : Op .nat sh} {m : Op .bool sh} {oth : Op dt sh}
    {pad : PaddingOption} {s₁ s₂ : BlockState}
    {ov : Tile .nat sh} {mv : Tile .bool sh} {otv : Tile dt sh}
    (ho1 : evalOp off s₁ = some ov) (ho2 : evalOp off s₂ = some ov)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (ht1 : evalOp oth s₁ = some otv) (ht2 : evalOp oth s₂ = some otv)
    (hMem : ∀ i, mv.data i = true → s₁.mem (Region.cast reg) (ov.data i) = s₂.mem (Region.cast reg) (ov.data i)) :
    ∃ v : Tile dt sh,
      evalOp (.load dt (.region reg off) (.maskOther m oth) pad) s₁ = some v ∧
      evalOp (.load dt (.region reg off) (.maskOther m oth) pad) s₂ = some v ∧
      v = ⟨fun i => if mv.data i then s₁.readMemValue dt (Region.cast reg) (ov.data i) else otv.data i⟩ := by
  refine ⟨⟨fun i => if mv.data i then s₁.readMemValue dt (Region.cast reg) (ov.data i) else otv.data i⟩, ?_, ?_, rfl⟩
  · simp only [evalOp, ho1, hm1, ht1, Bind.bind, Option.bind, ↓reduceIte]
  · simp only [evalOp, ho2, hm2, ht2, Bind.bind, Option.bind, ↓reduceIte, Option.some.injEq]
    apply tile_ext; intro i
    by_cases ha : mv.data i = true
    · simp only [ha, ↓reduceIte]
      exact (BlockState.readMemValue_congr dt (hMem i ha)).symm
    · simp only [Bool.not_eq_true] at ha; simp only [ha, Bool.false_eq_true, ↓reduceIte]

/-- `ProgramStructural` extraction from a single two-state lockstep execution theorem. -/
private theorem ProgramStructural.ofLockstep {k : Kernel} {own readDom : WriteFootprint} {s : BlockState}
    (hLock : ∀ s₁ s₂ : BlockState,
      s₁.AgreeOn (fun r o => readDom (r, o)) s₂ →
      s₁.pids = s.pids → s₁.regs = s.regs → s₁.undef = s.undef → s₁.numPids = s.numPids →
      ∃ F₁ F₂,
        exec k s₁ = some F₁ ∧ exec k s₂ = some F₂ ∧
        BlockState.WriteWithin own s₁ F₁ ∧ BlockState.WriteWithin own s₂ F₂ ∧
        F₁.AgreeOn (fun r o => own (r, o)) F₂) :
    ProgramStructural k own readDom s := by
  obtain ⟨F, _, hE, _, hW, _, _⟩ := hLock s s (BlockState.AgreeOn.refl _ s) rfl rfl rfl rfl
  refine ⟨F, hE, hW, fun m hAgree => ?_⟩
  have hAg : s.AgreeOn (fun r o => readDom (r, o)) { s with mem := m } :=
    ⟨fun r o h => (hAgree r o h).symm, rfl, rfl, rfl, rfl⟩
  obtain ⟨F₁, F₂, hE1, hE2, _, _, hOut⟩ := hLock s { s with mem := m } hAg rfl rfl rfl rfl
  have hEq : F₁ = F := Option.some.inj (hE1.symm.trans hE)
  subst hEq
  exact ⟨F₂, hE2, fun r o hOwn => (hOut.mem hOwn).symm⟩

/-- `Nat` division injectivity on block-strided offsets `p * B + l` with `l < B`. -/
private theorem block_offset_inj {B p₁ p₂ l₁ l₂ : Nat}
    (hl₁ : l₁ < B) (hl₂ : l₂ < B) (heq : p₁ * B + l₁ = p₂ * B + l₂) :
    p₁ = p₂ ∧ l₁ = l₂ := by
  have hB : 0 < B := by omega
  have hdiv := congrArg (· / B) heq
  dsimp only at hdiv
  rw [Nat.mul_comm p₁ B, Nat.mul_comm p₂ B, Nat.mul_add_div hB, Nat.mul_add_div hB,
      Nat.div_eq_of_lt hl₁, Nat.div_eq_of_lt hl₂, Nat.add_zero, Nat.add_zero] at hdiv
  subst hdiv
  exact ⟨rfl, by omega⟩

/-- Strided row injectivity `p₁ * stride + col₁ = p₂ * stride + col₂` when `col₁, col₂ < N ≤ stride`. -/
private theorem linear_step_inj_tail {a₁ a₂ b₁ b₂ s : Nat}
    (hb₁ : b₁ < s) (hb₂ : b₂ < s) (h : a₁ * s + b₁ = a₂ * s + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have hs : 0 < s := Nat.lt_of_le_of_lt (Nat.zero_le _) hb₁
  have hdiv := congrArg (· / s) h
  dsimp only at hdiv
  rw [Nat.mul_comm _ s, Nat.mul_comm _ s, Nat.mul_add_div hs, Nat.mul_add_div hs,
    Nat.div_eq_of_lt hb₁, Nat.div_eq_of_lt hb₂, Nat.add_zero, Nat.add_zero] at hdiv
  exact ⟨hdiv, by subst hdiv; omega⟩

private theorem mixed_radix_2_inj_tail {a₁ a₂ b₁ b₂ B sA sB : Nat}
    (hsB : 0 < sB) (hB : B * sB ≤ sA) (hb₁ : b₁ < B) (hb₂ : b₂ < B)
    (heq : a₁ * sA + b₁ * sB = a₂ * sA + b₂ * sB) : a₁ = a₂ ∧ b₁ = b₂ := by
  have h1 : b₁ * sB < sA := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hb₁ hsB) hB
  have h2 : b₂ * sB < sA := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hb₂ hsB) hB
  obtain ⟨ha, hb⟩ := linear_step_inj_tail h1 h2 heq
  exact ⟨ha, Nat.eq_of_mul_eq_mul_right hsB hb⟩

private theorem mixed_radix_3_inj_tail {a₁ a₂ b₁ b₂ c₁ c₂ B C sA sB sC : Nat}
    (hsC : 0 < sC) (hC : C * sC ≤ sB) (hB : B * sB ≤ sA)
    (hb₁ : b₁ < B) (hb₂ : b₂ < B) (hc₁ : c₁ < C) (hc₂ : c₂ < C)
    (heq : a₁ * sA + b₁ * sB + c₁ * sC = a₂ * sA + b₂ * sB + c₂ * sC) :
    a₁ = a₂ ∧ b₁ = b₂ ∧ c₁ = c₂ := by
  have hlt (b c : Nat) (hb : b < B) (hc : c < C) : b * sB + c * sC < sA := by
    have hc' : c * sC < sB := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc hsC) hC
    have hb' : (b + 1) * sB ≤ B * sB := Nat.mul_le_mul_right sB hb
    rw [Nat.add_mul, Nat.one_mul] at hb'; omega
  have heq' : a₁ * sA + (b₁ * sB + c₁ * sC) = a₂ * sA + (b₂ * sB + c₂ * sC) := by omega
  obtain ⟨ha, hbc⟩ := linear_step_inj_tail (hlt b₁ c₁ hb₁ hc₁) (hlt b₂ c₂ hb₂ hc₂) heq'
  obtain ⟨hb, hc⟩ := mixed_radix_2_inj_tail hsC hC hc₁ hc₂ hbc
  exact ⟨ha, hb, hc⟩

private theorem mixed_radix_4_inj_tail {a₁ a₂ b₁ b₂ c₁ c₂ d₁ d₂ B C D sA sB sC sD : Nat}
    (hsD : 0 < sD) (hD : D * sD ≤ sC) (hC : C * sC ≤ sB) (hB : B * sB ≤ sA)
    (hb₁ : b₁ < B) (hb₂ : b₂ < B) (hc₁ : c₁ < C) (hc₂ : c₂ < C) (hd₁ : d₁ < D) (hd₂ : d₂ < D)
    (heq : a₁ * sA + b₁ * sB + c₁ * sC + d₁ * sD = a₂ * sA + b₂ * sB + c₂ * sC + d₂ * sD) :
    a₁ = a₂ ∧ b₁ = b₂ ∧ c₁ = c₂ ∧ d₁ = d₂ := by
  have hlt (b c d : Nat) (hb : b < B) (hc : c < C) (hd : d < D) : b * sB + c * sC + d * sD < sA := by
    have hd' : d * sD < sC := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hd hsD) hD
    have hc' : (c + 1) * sC ≤ C * sC := Nat.mul_le_mul_right sC hc
    rw [Nat.add_mul, Nat.one_mul] at hc'
    have hb' : (b + 1) * sB ≤ B * sB := Nat.mul_le_mul_right sB hb
    rw [Nat.add_mul, Nat.one_mul] at hb'; omega
  have heq' : a₁ * sA + (b₁ * sB + c₁ * sC + d₁ * sD) = a₂ * sA + (b₂ * sB + c₂ * sC + d₂ * sD) := by omega
  obtain ⟨ha, hbcd⟩ := linear_step_inj_tail (hlt b₁ c₁ d₁ hb₁ hc₁ hd₁) (hlt b₂ c₂ d₂ hb₂ hc₂ hd₂) heq'
  obtain ⟨hb, hc, hd⟩ := mixed_radix_3_inj_tail hsD hD hC hc₁ hc₂ hd₁ hd₂ hbcd
  exact ⟨ha, hb, hc, hd⟩

private theorem strided_row_inj {N stride p₁ p₂ col₁ col₂ : Nat}
    (h1 : col₁ < N) (h2 : col₂ < N) (hS : N ≤ stride)
    (heq : p₁ * stride + col₁ = p₂ * stride + col₂) :
    p₁ = p₂ ∧ col₁ = col₂ := by
  have h1' : col₁ < stride := Nat.lt_of_lt_of_le h1 hS
  have h2' : col₂ < stride := Nat.lt_of_lt_of_le h2 hS
  exact block_offset_inj h1' h2' heq

/-- Helper: `cdiv(N, B) = (N + B - 1) / B` integer identity for `0 < B`. -/
private theorem int_cdiv_nat {N B : Nat} (hB : 0 < B) :
    ((N : Int) + ((B : Int) - 1)) / (B : Int) = (((N + B - 1) / B : Nat) : Int) := by
  have hnum : (N : Int) + ((B : Int) - 1) = ((N + B - 1 : Nat) : Int) := by omega
  rw [hnum, ← Int.natCast_ediv]

/-- Helper: `k * B < N ↔ k < (N + B - 1) / B` for `0 < B`. -/
private theorem mul_lt_iff_lt_cdiv {N B k : Nat} (hB : 0 < B) :
    k * B < N ↔ k < (N + B - 1) / B := by
  constructor
  · intro hlt
    have h1 : (k + 1) * B ≤ N + B - 1 := by
      have : (k + 1) * B = k * B + B := Nat.succ_mul k B
      omega
    have h2 : k + 1 ≤ (N + B - 1) / B := (Nat.le_div_iff_mul_le hB).mpr h1
    omega
  · intro hlt
    have h1 : k + 1 ≤ (N + B - 1) / B := hlt
    have h2 : (k + 1) * B ≤ N + B - 1 := (Nat.le_div_iff_mul_le hB).mp h1
    have : (k + 1) * B = k * B + B := Nat.succ_mul k B
    omega

/-- Helper: for any `col < N` and `0 < B`, writing `q = col / B`, `r = col % B`,
we have `r < B`, `q * B + r = col`, and `q * B < N`. -/
private theorem div_mod_block_decomp {N B col : Nat} (hB : 0 < B) (hcol : col < N) :
    col % B < B ∧ (col / B) * B + col % B = col ∧ (col / B) * B < N := by
  have hmod : col % B < B := Nat.mod_lt col hB
  have hdm : (col / B) * B + col % B = col := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod col B
  exact ⟨hmod, hdm, by omega⟩

/-- Helper: evaluate `ptr + castIntToNat(offsets)` for a scalar base pointer and non-scalar int offsets. -/
private theorem evalOp_ptrAdd_castIntToNat {d : Nat} {ds : TileShape}
    (st : BlockState) (pName oName : RegName) (reg : RegionName) (base : Nat)
    (offV : Tile .int (d :: ds)) (offNat : TileIndex (d :: ds) → Nat)
    (hp : st.regs .ptr [] pName = some (Tile.scalar (reg, base)))
    (ho : st.regs .int (d :: ds) oName = some offV)
    (hoff : ∀ i, (offV.data i).toNat = offNat i) :
    evalOp (.ptrAdd .scalarL (.ref .ptr [] pName) (.castIntToNat (.ref .int (d :: ds) oName))) st =
      some ⟨fun i => (reg, base + offNat i)⟩ := by
  simp only [evalOp, hp, ho, Bind.bind, Option.bind, Option.some.injEq]
  apply tile_ext; intro i
  simp only [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data, hoff i]

/-! ## Row 1: `kldiv_compute` (`KldivCompute.KernelDSL.originalForInputs` / `kernel`) -/

section KldivComputeRow
open VeriTile.Bench.Repairs.KldivCompute.KernelDSL
open VeriTile.Bench.TritonBenchG.KldivCompute.TypedSource

/-- `KldivCompute.KernelDSL.originalForInputs` lowers cleanly via `ComputeKernel.toAlgorithm?`
for every supported input storage pair and output storage type. -/
theorem kldiv_compute_toAlgorithm_ok (pair : Inputs) (outType : Storage)
    (x_ptr y_ptr output_ptr : RegionName) (N BLOCK_SIZE : Nat) :
    (originalForInputs pair outType x_ptr y_ptr output_ptr N BLOCK_SIZE).toAlgorithm? =
      .ok (originalForInputs pair outType x_ptr y_ptr output_ptr N BLOCK_SIZE).toAlgKernel := by
  cases pair with
  | left x y => cases x <;> cases y <;> cases outType <;> rfl
  | right x y => cases x <;> cases y <;> cases outType <;> rfl

/-- `KldivCompute.KernelDSL.commutedForInputs` lowers cleanly via `ComputeKernel.toAlgorithm?`
for every supported input storage pair and output storage type. -/
theorem kldiv_compute_commuted_toAlgorithm_ok (pair : Inputs) (outType : Storage)
    (x_ptr y_ptr output_ptr : RegionName) (N BLOCK_SIZE : Nat) :
    (commutedForInputs pair outType x_ptr y_ptr output_ptr N BLOCK_SIZE).toAlgorithm? =
      .ok (commutedForInputs pair outType x_ptr y_ptr output_ptr N BLOCK_SIZE).toAlgKernel := by
  cases pair with
  | left x y => cases x <;> cases y <;> cases outType <;> rfl
  | right x y => cases x <;> cases y <;> cases outType <;> rfl

/-- Output footprint owned by program `pid` in `kldiv_compute`:
elements `pid * BLOCK_SIZE + l < N` (`l < BLOCK_SIZE`) of `output_ptr`. -/
def kldivComputeOwn (output_ptr : RegionName) (N BLOCK_SIZE pid : Nat) : WriteFootprint :=
  fun a => a.1 = output_ptr ∧ ∃ l, l < BLOCK_SIZE ∧ pid * BLOCK_SIZE + l < N ∧ a.2 = pid * BLOCK_SIZE + l

/-- Tight per-program read domain of program `pid` in `kldiv_compute`:
active elements `pid * BLOCK_SIZE + l < N` (`l < BLOCK_SIZE`) of `x_ptr` and `y_ptr`. -/
def kldivComputeRead (x_ptr y_ptr : RegionName) (N BLOCK_SIZE pid : Nat) : WriteFootprint :=
  fun a => (a.1 = x_ptr ∨ a.1 = y_ptr) ∧
    ∃ l, l < BLOCK_SIZE ∧ pid * BLOCK_SIZE + l < N ∧ a.2 = pid * BLOCK_SIZE + l

private theorem kldiv_compute_fp32_lockstep (x_ptr y_ptr output_ptr : RegionName) (N BLOCK_SIZE : Nat) :
    ∀ (s₁ s₂ : BlockState),
      s₁.AgreeOn (fun r o => kldivComputeRead x_ptr y_ptr N BLOCK_SIZE (s₁.pids 0) (r, o)) s₂ →
      ∃ F₁ F₂,
        exec (originalForKernel .fp32 .fp32 .fp32 x_ptr y_ptr output_ptr N BLOCK_SIZE).toAlgKernel s₁ = some F₁ ∧
        exec (originalForKernel .fp32 .fp32 .fp32 x_ptr y_ptr output_ptr N BLOCK_SIZE).toAlgKernel s₂ = some F₂ ∧
        BlockState.WriteWithin (kldivComputeOwn output_ptr N BLOCK_SIZE (s₁.pids 0)) s₁ F₁ ∧
        BlockState.WriteWithin (kldivComputeOwn output_ptr N BLOCK_SIZE (s₁.pids 0)) s₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivComputeOwn output_ptr N BLOCK_SIZE (s₁.pids 0) (r, o)) F₂ := by
  intro s₁ s₂ hAg
  let pid := s₁.pids 0
  let offV : Tile .nat [BLOCK_SIZE] := ⟨fun i => pid * BLOCK_SIZE + i.1.val⟩
  let maskV : Tile .bool [BLOCK_SIZE] := ⟨fun i => decide (pid * BLOCK_SIZE + i.1.val < N)⟩
  let k := (originalForKernel .fp32 .fp32 .fp32 x_ptr y_ptr output_ptr N BLOCK_SIZE).toAlgKernel
  have hPids : s₂.pids 0 = pid := by rw [← hAg.pids]
  -- Prefix [0..3]: pid, block_start, offsets, mask
  have hPre : ∀ (st : BlockState), st.pids 0 = pid →
      ∃ s4, stepStmts (k.body.take 4) st = some s4 ∧
        s4.mem = st.mem ∧ s4.undef = st.undef ∧
        s4.regs .nat [BLOCK_SIZE] "offsets" = some offV ∧
        s4.regs .bool [BLOCK_SIZE] "mask" = some maskV := by
    intro st hp
    dsimp only [k, originalForKernel, originalForInputs, callSignature, Wide.storage,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind, List.take]
    rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
    rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
    rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
    rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
    simp only [stepStmts.nil]
    refine ⟨_, rfl, rfl, rfl, ?_, ?_⟩
    · simp only [BlockState.setReg, show ("offsets" : RegName) ≠ "mask" by decide, ↓reduceDIte, castTile, Option.some.injEq]
      apply tile_ext; intro i; simp [offV, hp, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex]; rfl
    · simp only [BlockState.setReg_same, Option.some.injEq]
      apply tile_ext; intro i; simp [maskV, hp, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex]; rfl
  -- Note s4_1 and s4_2 agree on readDom
  have hPreAg : ∃ s4₁ s4₂,
      stepStmts (k.body.take 4) s₁ = some s4₁ ∧ stepStmts (k.body.take 4) s₂ = some s4₂ ∧
      s4₁.mem = s₁.mem ∧ s4₂.mem = s₂.mem ∧
      s4₁.AgreeOn (fun r o => kldivComputeRead x_ptr y_ptr N BLOCK_SIZE pid (r, o)) s4₂ ∧
      s4₁.regs .nat [BLOCK_SIZE] "offsets" = some offV ∧
      s4₁.regs .bool [BLOCK_SIZE] "mask" = some maskV := by
    obtain ⟨s4₁, h41, hm1, _, ho1, hmk1⟩ := hPre s₁ rfl
    obtain ⟨s4₂, h42, hm2, _, _, _⟩ := hPre s₂ hPids
    -- Because take 4 is pure (no loads/stores), s4₁ and s4₂ are identical up to mem
    have hEqMem : ∀ (st : BlockState),
        stepStmts (k.body.take 4) { st with mem := s₂.mem } =
          (stepStmts (k.body.take 4) st).map (fun u => { u with mem := s₂.mem }) := by
      intro st
      dsimp only [k, originalForKernel, originalForInputs, callSignature, Wide.storage,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      rw [stepStmts.cons_some (by simp [stepStmt]; rfl)]
      simp only [stepStmts.nil]; rfl
    have h42' : s4₂ = { s4₁ with mem := s₂.mem } := by
      have h := hEqMem s₁
      rw [← agreeOn_eq_with_mem hAg, h42, h41] at h
      exact Option.some.inj h
    refine ⟨s4₁, s4₂, h41, h42, hm1, hm2, ?_, ho1, hmk1⟩
    rw [h42']
    exact ⟨fun r o h => by rw [hm1]; exact hAg.mem h, rfl, rfl, rfl, rfl⟩
  obtain ⟨s4₁, s4₂, h41, h42, hm41, hm42, hAg4, ho4, hmk4⟩ := hPreAg
  have ho4₂ : s4₂.regs .nat [BLOCK_SIZE] "offsets" = some offV := by rw [← hAg4.regs]; exact ho4
  have hmk4₂ : s4₂.regs .bool [BLOCK_SIZE] "mask" = some maskV := by rw [← hAg4.regs]; exact hmk4
  -- Load x
  obtain ⟨vx, hvx1, hvx2⟩ := evalOp_load_region_mask_agree (dt := .real) (sh := [BLOCK_SIZE])
    (r := x_ptr) (off := .ref .nat [BLOCK_SIZE] "offsets") (m := .ref .bool [BLOCK_SIZE] "mask")
    (pad := .zero) (ov := offV) (mv := maskV)
    (by simp [ho4]) (by simp [ho4₂]) (by simp [hmk4]) (by simp [hmk4₂])
    hAg4.undef (fun i ha => hAg4.mem ⟨Or.inl rfl, i.1.val, i.1.isLt, of_decide_eq_true ha, rfl⟩)
  let s5₁ := s4₁.setReg "x" .real [BLOCK_SIZE] vx
  let s5₂ := s4₂.setReg "x" .real [BLOCK_SIZE] vx
  have hAg5 : s5₁.AgreeOn (fun r o => kldivComputeRead x_ptr y_ptr N BLOCK_SIZE pid (r, o)) s5₂ :=
    hAg4.setReg _ _ _ _
  have ho5₁ : s5₁.regs .nat [BLOCK_SIZE] "offsets" = some offV := by simp [s5₁, BlockState.setReg, ho4]
  have ho5₂ : s5₂.regs .nat [BLOCK_SIZE] "offsets" = some offV := by rw [← hAg5.regs]; exact ho5₁
  have hmk5₁ : s5₁.regs .bool [BLOCK_SIZE] "mask" = some maskV := by simp [s5₁, BlockState.setReg, hmk4]
  have hmk5₂ : s5₂.regs .bool [BLOCK_SIZE] "mask" = some maskV := by rw [← hAg5.regs]; exact hmk5₁
  -- Load y
  obtain ⟨vy, hvy1, hvy2⟩ := evalOp_load_region_mask_agree (dt := .real) (sh := [BLOCK_SIZE])
    (r := y_ptr) (off := .ref .nat [BLOCK_SIZE] "offsets") (m := .ref .bool [BLOCK_SIZE] "mask")
    (pad := .zero) (ov := offV) (mv := maskV)
    (by simp [ho5₁]) (by simp [ho5₂]) (by simp [hmk5₁]) (by simp [hmk5₂])
    hAg5.undef (fun i ha => hAg5.mem ⟨Or.inr rfl, i.1.val, i.1.isLt, of_decide_eq_true ha, rfl⟩)
  let s6₁ := s5₁.setReg "y" .real [BLOCK_SIZE] vy
  let s6₂ := s5₂.setReg "y" .real [BLOCK_SIZE] vy
  have hAg6 : s6₁.AgreeOn (fun r o => kldivComputeRead x_ptr y_ptr N BLOCK_SIZE pid (r, o)) s6₂ :=
    hAg5.setReg _ _ _ _
  -- Compute output (pure FP op, completely opaque!)
  let outV : Tile .real [BLOCK_SIZE] :=
    Tile.bop NumericDType.real.mul Broadcast.nil.consSame vx
      (Tile.uop WithBot.realLog (Tile.bop NumericDType.real.div Broadcast.nil.consSame vx vy))
  let s7₁ := s6₁.setReg "output" .real [BLOCK_SIZE] outV
  let s7₂ := s6₂.setReg "output" .real [BLOCK_SIZE] outV
  have hAg7 : s7₁.AgreeOn (fun r o => kldivComputeRead x_ptr y_ptr N BLOCK_SIZE pid (r, o)) s7₂ :=
    hAg6.setReg _ _ _ _
  -- Store output
  have hStore := stepStmt_store_region_mask_agree (dt := .real) (sh := [BLOCK_SIZE])
    (reg := output_ptr) (off := .ref .nat [BLOCK_SIZE] "offsets")
    (val := .ref .real [BLOCK_SIZE] "output") (m := .ref .bool [BLOCK_SIZE] "mask")
    (ov := offV) (vv := outV) (mv := maskV)
    (own := kldivComputeOwn output_ptr N BLOCK_SIZE pid) hAg7
    (by simp [s7₁, BlockState.setReg]) (by simp [evalOp_ref, ← hAg7.regs, s7₁, BlockState.setReg])
    (by simp [s7₁, s6₁, s5₁, BlockState.setReg, hmk4])
    (by simp [evalOp_ref, ← hAg7.regs, s7₁, s6₁, s5₁, BlockState.setReg, hmk4])
    (by simp [s7₁, s6₁, s5₁, BlockState.setReg, ho4])
    (by simp [evalOp_ref, ← hAg7.regs, s7₁, s6₁, s5₁, BlockState.setReg, ho4])
    (fun i ha => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true ha, rfl⟩)
  obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, hAgF⟩ := hStore
  -- Stitch take 4 ++ drop 4
  have hStitch : ∀ (st s4 F : BlockState),
      stepStmts (k.body.take 4) st = some s4 →
      evalOp (.load .real (.region x_ptr (.ref .nat [BLOCK_SIZE] "offsets")) (.mask (.ref .bool [BLOCK_SIZE] "mask"))) s4 = some vx →
      evalOp (.load .real (.region y_ptr (.ref .nat [BLOCK_SIZE] "offsets")) (.mask (.ref .bool [BLOCK_SIZE] "mask"))) (s4.setReg "x" .real [BLOCK_SIZE] vx) = some vy →
      stepStmt (.store .real [BLOCK_SIZE] (.region output_ptr (.ref .nat [BLOCK_SIZE] "offsets")) (.ref .real [BLOCK_SIZE] "output") (.mask (.ref .bool [BLOCK_SIZE] "mask")))
        (((s4.setReg "x" .real [BLOCK_SIZE] vx).setReg "y" .real [BLOCK_SIZE] vy).setReg "output" .real [BLOCK_SIZE] outV) = some F →
      exec k st = some F := by
    intro st s4 F h4 hx hy hst
    have hSplit : k.body = k.body.take 4 ++ k.body.drop 4 := (List.take_append_drop 4 k.body).symm
    change stepStmts k.body st = some F
    rw [hSplit, stepStmts.append_some h4]
    dsimp only [k, originalForKernel, originalForInputs, callSignature, Wide.storage,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind, List.drop]
    rw [stepStmts.cons_some (by simp only [stepStmt, hx]; rfl)]
    rw [stepStmts.cons_some (by simp only [stepStmt, hy]; rfl)]
    rw [stepStmts.cons_some (by
      have hxR : ((s4.setReg "x" .real [BLOCK_SIZE] vx).setReg "y" .real [BLOCK_SIZE] vy).regs .real [BLOCK_SIZE] "x" = some vx := by
        simp [BlockState.setReg]
      have hyR : ((s4.setReg "x" .real [BLOCK_SIZE] vx).setReg "y" .real [BLOCK_SIZE] vy).regs .real [BLOCK_SIZE] "y" = some vy := by
        simp [BlockState.setReg]
      simp only [stepStmt, evalOp, hxR, hyR]; rfl)]
    rw [stepStmts.cons_some hst]
    simp only [stepStmts.nil]
  refine ⟨F₁, F₂, hStitch s₁ s4₁ F₁ h41 hvx1 hvy1 hSt1, hStitch s₂ s4₂ F₂ h42 hvx2 hvy2 hSt2,
    fun r o hnot => (congrFun (congrFun hm41 r) o).symm.trans (hW1 r o hnot),
    fun r o hnot => (congrFun (congrFun hm42 r) o).symm.trans (hW2 r o hnot),
    agreeOn_mono hAgF fun r o hOwn => ?_⟩
  rcases hOwn with ⟨hr, l, hlB, hlN, ho⟩
  exact Or.inr ⟨(⟨l, hlB⟩, PUnit.unit), decide_eq_true hlN, hr, ho⟩

/-- Row 1 (`kldiv_compute`): every written cell lies in `output_ptr` within `[0, N)`. -/
theorem kldiv_compute_foot_inBounds (output_ptr : RegionName) (N BLOCK_SIZE G : Nat)
    (idx : GridIndex ⟨[G]⟩) (r : RegionName) (o : Nat)
    (ha : kldivComputeOwn output_ptr N BLOCK_SIZE (idx.toPids 0) (r, o)) :
    o < regionAlloc output_ptr N r := by
  rcases ha with ⟨rfl, l, _, hlt, rfl⟩
  simpa [regionAlloc] using hlt

/-- Whole-grid structural theorem for `kldiv_compute` (`originalForKernel .fp32 .fp32 .fp32`,
which is definitionally `KldivCompute.KernelDSL.kernel p`) over any 1D grid `⟨[G]⟩`. -/
theorem kldiv_compute_structural (x_ptr y_ptr output_ptr : RegionName) (N BLOCK_SIZE G : Nat)
    (s : BlockState) :
    GridStructural
      (originalForKernel .fp32 .fp32 .fp32 x_ptr y_ptr output_ptr N BLOCK_SIZE).toAlgKernel
      ⟨[G]⟩
      (fun idx => kldivComputeOwn output_ptr N BLOCK_SIZE (idx.toPids 0))
      (fun idx => kldivComputeRead x_ptr y_ptr N BLOCK_SIZE (idx.toPids 0))
      (regionAlloc output_ptr N)
      s := by
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G]⟩),
      ProgramStructural
        (originalForKernel .fp32 .fp32 .fp32 x_ptr y_ptr output_ptr N BLOCK_SIZE).toAlgKernel
        (kldivComputeOwn output_ptr N BLOCK_SIZE (idx.toPids 0))
        (kldivComputeRead x_ptr y_ptr N BLOCK_SIZE (idx.toPids 0))
        (st.withGridIndex idx) := by
    intro st idx
    exact ProgramStructural.ofLockstep fun s₁ s₂ hAg hp _ _ _ => by
      have hp0 : s₁.pids 0 = idx.toPids 0 := congrFun hp 0
      rw [← hp0] at hAg ⊢
      exact kldiv_compute_fp32_lockstep x_ptr y_ptr output_ptr N BLOCK_SIZE s₁ s₂ hAg
  refine GridStructural.ofProgram (fun idx => hProg s idx) (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (kldiv_compute_foot_inBounds output_ptr N BLOCK_SIZE G)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, l₁, hl₁, _, ho₁⟩
    rcases h₂ with ⟨_, l₂, hl₂, _, ho₂⟩
    exact hne (grid1_ext (block_offset_inj hl₁ hl₂ (ho₁.symm.trans ho₂)).1)

end KldivComputeRow

/-! ## Row 2: `kldiv_ops` (`KldivOps.forwardKernel` & `KldivOps.backwardKernel`) -/

section KldivOpsRow
open VeriTile.Bench.Repairs.KldivOps
open VeriTile.Bench.TritonBenchG.KldivOps.TypedSource

/-- `KldivOps.forwardKernel` lowers cleanly via `ComputeKernel.toAlgorithm?` for all
`log_target : Bool` and `reduction : Nat`. -/
theorem kldiv_ops_forward_toAlgorithm_ok
    (y_ptr gt_ptr loss_ptr : RegionName) (y_stride gt_stride loss_stride n_cols BLOCK_SIZE : Nat)
    (log_target : Bool) (reduction : Nat) :
    (forwardKernel y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction).toAlgorithm? =
      .ok (forwardKernel y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction).toAlgKernel := by
  rfl

/-- `KldivOps.backwardKernel` lowers cleanly via `ComputeKernel.toAlgorithm?` for every
supported `(target, output)` storage pair. -/
theorem kldiv_ops_backward_toAlgorithm_ok
    (target : BackwardTarget) (output : Storage) (target_ptr new_grads_ptr : RegionName)
    (target_stride new_grads_stride n_cols BLOCK_SIZE : Nat) :
    (backwardKernel target output target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE).toAlgorithm? =
      .ok (backwardKernel target output target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE).toAlgKernel := by
  cases target with
  | ordinary d => cases d <;> cases output <;> rfl
  | logarithmic d => cases d <;> cases output <;> rfl

/-- Output footprint owned by program `pid` in `KldivOps.forwardKernel`:
when `reduction = 0` (`NONE`), columns `0 ≤ col < n_cols` of row `pid` in `loss_ptr`;
when `reduction ≠ 0`, the single scalar reduction cell `(loss_ptr, pid * loss_stride)`. -/
def kldivOpsFwdOwn (loss_ptr : RegionName) (loss_stride n_cols reduction pid : Nat) : WriteFootprint :=
  if reduction = 0 then
    fun a => a.1 = loss_ptr ∧ ∃ col, col < n_cols ∧ a.2 = pid * loss_stride + col
  else
    fun a => a = (loss_ptr, pid * loss_stride)

/-- Tight per-program read domain of program `pid` in `KldivOps.forwardKernel`:
columns `0 ≤ col < n_cols` of row `pid` in `y_ptr` and `gt_ptr`. -/
def kldivOpsFwdRead (y_ptr gt_ptr : RegionName) (y_stride gt_stride n_cols pid : Nat) : WriteFootprint :=
  fun a =>
    (a.1 = y_ptr ∧ ∃ col, col < n_cols ∧ a.2 = pid * y_stride + col) ∨
    (a.1 = gt_ptr ∧ ∃ col, col < n_cols ∧ a.2 = pid * gt_stride + col)

private abbrev kldivOpsFwdLoopBody
    (y_ptr gt_ptr loss_ptr : RegionName) (y_stride gt_stride loss_stride n_cols BLOCK_SIZE : Nat)
    (log_target : Bool) (reduction : Nat) : List Stmt :=
  match (forwardKernel y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction).toAlgKernel.body.drop 10 with
  | (.forRangeInt _ _ _ _ body) :: _ => body
  | _ => []

private abbrev kldivOpsFwdTail2
    (y_ptr gt_ptr loss_ptr : RegionName) (y_stride gt_stride loss_stride n_cols BLOCK_SIZE : Nat)
    (log_target : Bool) (reduction : Nat) : List Stmt :=
  (kldivOpsFwdLoopBody y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction).drop 4

/-- Loop invariant for `KldivOps.forwardKernel` over `i = cur, cur + BLOCK_SIZE, ... < n_cols`. -/
private theorem kldiv_ops_fwd_loop_lockstep
    (y_ptr gt_ptr loss_ptr : RegionName) (y_stride gt_stride loss_stride n_cols BLOCK_SIZE : Nat)
    (log_target : Bool) (reduction : Nat) (pid : Nat)
    (hB : 0 < BLOCK_SIZE) :
    ∀ (rem cur : Nat), rem = n_cols - cur → ∀ (s₁ s₂ : BlockState)
      (ls0 : Tile .real []), (log_target = false → ∃ e, s₁.regs .real [] "eps" = some e) →
      s₁.AgreeOn (fun r o => kldivOpsFwdRead y_ptr gt_ptr y_stride gt_stride n_cols pid (r, o) ∨
        (reduction = 0 ∧ r = loss_ptr ∧ ∃ col, col < min cur n_cols ∧ o = pid * loss_stride + col)) s₂ →
      s₁.regs .ptr [] "y_ptr" = some (Tile.scalar (y_ptr, pid * y_stride)) →
      s₁.regs .ptr [] "gt_ptr" = some (Tile.scalar (gt_ptr, pid * gt_stride)) →
      s₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * loss_stride)) →
      s₁.regs .int [BLOCK_SIZE] "base_offsets" = some ⟨fun i => (i.1.val : Int)⟩ →
      s₁.regs .real [] "loss_sum" = some ls0 →
      ∃ F₁ F₂ lsF,
        stepForRangeIntAux "i" (cur : Int) (n_cols : Int) BLOCK_SIZE
          (kldivOpsFwdLoopBody y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction) s₁ = some F₁ ∧
        stepForRangeIntAux "i" (cur : Int) (n_cols : Int) BLOCK_SIZE
          (kldivOpsFwdLoopBody y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction) s₂ = some F₂ ∧
        BlockState.WriteWithin (kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction pid) s₁ F₁ ∧
        BlockState.WriteWithin (kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction pid) s₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivOpsFwdRead y_ptr gt_ptr y_stride gt_stride n_cols pid (r, o) ∨
          (reduction = 0 ∧ r = loss_ptr ∧ ∃ col, col < n_cols ∧ o = pid * loss_stride + col)) F₂ ∧
        F₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * loss_stride)) ∧
        F₁.regs .real [] "loss_sum" = some lsF := by
  intro rem
  induction rem using Nat.strongRecOn with
  | ind rem ih =>
    intro cur hrem s₁ s₂ ls0 hEps hAg hY hG hL hBase hLS
    have hBne : BLOCK_SIZE ≠ 0 := Nat.ne_of_gt hB
    by_cases hlt : cur < n_cols
    · have hltI : (cur : Int) < (n_cols : Int) := Int.ofNat_lt.mpr hlt
      rw [stepForRangeIntAux_lt hBne hltI, stepForRangeIntAux_lt hBne hltI]
      let u0₁ := s₁.setReg "i" .int [] (Tile.scalar (cur : Int))
      let u0₂ := s₂.setReg "i" .int [] (Tile.scalar (cur : Int))
      have hAg0 := hAg.setReg "i" .int [] (Tile.scalar (cur : Int))
      let offV : Tile .int [BLOCK_SIZE] := ⟨fun i => (cur : Int) + (i.1.val : Int)⟩
      let maskV : Tile .bool [BLOCK_SIZE] := ⟨fun i => decide (cur + i.1.val < n_cols)⟩
      let u2₁ := (u0₁.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV
      let u2₂ := (u0₂.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV
      have hAg2 := (hAg0.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV
      have hOffNat : ∀ i : TileIndex [BLOCK_SIZE], (offV.data i).toNat = cur + i.1.val := fun i => by
        show ((cur : Int) + (i.1.val : Int)).toNat = cur + i.1.val; omega
      -- Load y and y_true at active offsets
      let yPtrV : Tile .ptr [BLOCK_SIZE] := ⟨fun i => (y_ptr, pid * y_stride + (cur + i.1.val))⟩
      let gtPtrV : Tile .ptr [BLOCK_SIZE] := ⟨fun i => (gt_ptr, pid * gt_stride + (cur + i.1.val))⟩
      have hY21 : u2₁.regs .ptr [] "y_ptr" = some (Tile.scalar (y_ptr, pid * y_stride)) := by simp [u2₁, u0₁, BlockState.setReg, hY]
      have hO21 : u2₁.regs .int [BLOCK_SIZE] "offsets" = some offV := by simp [u2₁, BlockState.setReg]
      have hYptr1 := evalOp_ptrAdd_castIntToNat u2₁ "y_ptr" "offsets" y_ptr (pid * y_stride) offV _ hY21 hO21 hOffNat
      have hYptr2 := evalOp_ptrAdd_castIntToNat u2₂ "y_ptr" "offsets" y_ptr (pid * y_stride) offV _
        (by rw [← hAg2.regs]; exact hY21) (by rw [← hAg2.regs]; exact hO21) hOffNat
      have hM1 : evalOp (.ref .bool [BLOCK_SIZE] "mask") u2₁ = some maskV := by simp [u2₁, BlockState.setReg]
      have hM2 : evalOp (.ref .bool [BLOCK_SIZE] "mask") u2₂ = some maskV := by
        rw [evalOp_ref, ← hAg2.regs]; simp [BlockState.setReg]
      obtain ⟨vy, hvy1, hvy2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BLOCK_SIZE])
        (pad := .zero) (pv := yPtrV) (mv := maskV) (ov := ⟨fun _ => some 0.0⟩)
        (oth := .broadcast (.const 0.0) [BLOCK_SIZE])
        hYptr1 hYptr2 hM1 hM2 (by simp) (by simp)
        (fun i ha => hAg2.mem (Or.inl (Or.inl ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)))
      let u3₁ := u2₁.setReg "y" .real [BLOCK_SIZE] vy
      let u3₂ := u2₂.setReg "y" .real [BLOCK_SIZE] vy
      have hAg3 := hAg2.setReg "y" .real [BLOCK_SIZE] vy
      have hG31 : u3₁.regs .ptr [] "gt_ptr" = some (Tile.scalar (gt_ptr, pid * gt_stride)) := by simp [u3₁, u2₁, u0₁, BlockState.setReg, hG]
      have hO31 : u3₁.regs .int [BLOCK_SIZE] "offsets" = some offV := by simp [u3₁, u2₁, BlockState.setReg]
      have hGptr1 := evalOp_ptrAdd_castIntToNat u3₁ "gt_ptr" "offsets" gt_ptr (pid * gt_stride) offV _ hG31 hO31 hOffNat
      have hGptr2 := evalOp_ptrAdd_castIntToNat u3₂ "gt_ptr" "offsets" gt_ptr (pid * gt_stride) offV _
        (by rw [← hAg3.regs]; exact hG31) (by rw [← hAg3.regs]; exact hO31) hOffNat
      have hM31 : evalOp (.ref .bool [BLOCK_SIZE] "mask") u3₁ = some maskV := by simp [u3₁, u2₁, BlockState.setReg]
      have hM32 : evalOp (.ref .bool [BLOCK_SIZE] "mask") u3₂ = some maskV := by
        rw [evalOp_ref, ← hAg3.regs]; simp [BlockState.setReg]
      obtain ⟨vgt, hvgt1, hvgt2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BLOCK_SIZE])
        (pad := .zero) (pv := gtPtrV) (mv := maskV) (ov := ⟨fun _ => some 0.0⟩)
        (oth := .broadcast (.const 0.0) [BLOCK_SIZE])
        hGptr1 hGptr2 hM31 hM32 (by simp) (by simp)
        (fun i ha => hAg3.mem (Or.inl (Or.inr ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)))
      let u4₁ := u3₁.setReg "y_true" .real [BLOCK_SIZE] vgt
      let u4₂ := u3₂.setReg "y_true" .real [BLOCK_SIZE] vgt
      have hAg4 := hAg3.setReg "y_true" .real [BLOCK_SIZE] vgt
      -- Step tail [4, 5]: `if not log_target` then `if reduction == 0`
      have hTail : ∃ (u6₁ u6₂ : BlockState) (ls1 : Tile .real []),
          stepStmts (kldivOpsFwdTail2 y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction) u4₁ = some u6₁ ∧
          stepStmts (kldivOpsFwdTail2 y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction) u4₂ = some u6₂ ∧
          BlockState.WriteWithin (kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction pid) u4₁ u6₁ ∧
          BlockState.WriteWithin (kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction pid) u4₂ u6₂ ∧
          u6₁.AgreeOn (fun r o => kldivOpsFwdRead y_ptr gt_ptr y_stride gt_stride n_cols pid (r, o) ∨
            (reduction = 0 ∧ r = loss_ptr ∧ ∃ col, col < min (cur + BLOCK_SIZE) n_cols ∧ o = pid * loss_stride + col)) u6₂ ∧
          u6₁.regs .ptr [] "y_ptr" = some (Tile.scalar (y_ptr, pid * y_stride)) ∧
          u6₁.regs .ptr [] "gt_ptr" = some (Tile.scalar (gt_ptr, pid * gt_stride)) ∧
          u6₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * loss_stride)) ∧
          u6₁.regs .int [BLOCK_SIZE] "base_offsets" = some ⟨fun i => (i.1.val : Int)⟩ ∧
          u6₁.regs .real [] "loss_sum" = some ls1 ∧
          (log_target = false → ∃ e, u6₁.regs .real [] "eps" = some e) := by
        -- First compute opaque `vLoss` from `if not log_target`
        have hLossVal : ∃ (vLoss : Tile .real [BLOCK_SIZE]),
            stepStmt (if log_target then
              Stmt.ifThenElse (.boolNot (.constBool true))
                [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true")
                  (.sub NumericDType.real Broadcast.nil.consSame (.log (.maximumFloat .real .scalarR (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [] "eps"))) (.ref .real [BLOCK_SIZE] "y")))]
                [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.exp (.ref .real [BLOCK_SIZE] "y_true"))
                  (.sub NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [BLOCK_SIZE] "y")))]
            else
              Stmt.ifThenElse (.boolNot (.constBool false))
                [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true")
                  (.sub NumericDType.real Broadcast.nil.consSame (.log (.maximumFloat .real .scalarR (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [] "eps"))) (.ref .real [BLOCK_SIZE] "y")))]
                [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.exp (.ref .real [BLOCK_SIZE] "y_true"))
                  (.sub NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [BLOCK_SIZE] "y")))]) u4₁ =
              some (u4₁.setReg "loss" .real [BLOCK_SIZE] vLoss) ∧
            stepStmt (if log_target then
              Stmt.ifThenElse (.boolNot (.constBool true))
                [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true")
                  (.sub NumericDType.real Broadcast.nil.consSame (.log (.maximumFloat .real .scalarR (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [] "eps"))) (.ref .real [BLOCK_SIZE] "y")))]
                [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.exp (.ref .real [BLOCK_SIZE] "y_true"))
                  (.sub NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [BLOCK_SIZE] "y")))]
            else
              Stmt.ifThenElse (.boolNot (.constBool false))
                [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true")
                  (.sub NumericDType.real Broadcast.nil.consSame (.log (.maximumFloat .real .scalarR (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [] "eps"))) (.ref .real [BLOCK_SIZE] "y")))]
                [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.exp (.ref .real [BLOCK_SIZE] "y_true"))
                  (.sub NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [BLOCK_SIZE] "y")))]) u4₂ =
              some (u4₂.setReg "loss" .real [BLOCK_SIZE] vLoss) := by
          have hY1 : u4₁.regs .real [BLOCK_SIZE] "y" = some vy := by simp [u4₁, u3₁, BlockState.setReg]
          have hY2 : u4₂.regs .real [BLOCK_SIZE] "y" = some vy := by rw [← hAg4.regs]; exact hY1
          have hGT1 : u4₁.regs .real [BLOCK_SIZE] "y_true" = some vgt := by simp [u4₁, BlockState.setReg]
          have hGT2 : u4₂.regs .real [BLOCK_SIZE] "y_true" = some vgt := by rw [← hAg4.regs]; exact hGT1
          cases hltg : log_target
          · obtain ⟨epsV, hEpsEq⟩ := hEps hltg
            have hE1 : u4₁.regs .real [] "eps" = some epsV := by simp [u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hEpsEq]
            have hE2 : u4₂.regs .real [] "eps" = some epsV := by rw [← hAg4.regs]; exact hE1
            have hMax : ∀ (u : BlockState),
                u.regs .real [BLOCK_SIZE] "y_true" = some vgt → u.regs .real [] "eps" = some epsV →
                evalOp (.maximumFloat .real .scalarR (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [] "eps")) u =
                  some (Tile.bop (fun a b => FloatDType.real.ofWithBot (max (FloatDType.real.toWithBot a) (FloatDType.real.toWithBot b))) Broadcast.scalarR vgt epsV) := by
              intro u hgt he
              unfold evalOp
              simp [hgt, he]
            let vMax := Tile.bop (fun a b => FloatDType.real.ofWithBot (max (FloatDType.real.toWithBot a) (FloatDType.real.toWithBot b))) Broadcast.scalarR vgt epsV
            let vL : Tile .real [BLOCK_SIZE] :=
              Tile.bop NumericDType.real.mul Broadcast.nil.consSame vgt
                (Tile.bop NumericDType.real.sub Broadcast.nil.consSame (Tile.uop WithBot.realLog vMax) vy)
            refine ⟨vL, ?_, ?_⟩
            · simp only [Bool.false_eq_true, ↓reduceIte]
              rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp]; rfl), if_pos rfl,
                  stepStmts.cons_some (by
                    have hLog1 : evalOp (.log (.maximumFloat .real .scalarR (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [] "eps"))) u4₁ =
                        some (Tile.uop WithBot.realLog vMax) := by
                      unfold evalOp; unfold evalOp; simp [hGT1, hE1, vMax]
                    unfold stepStmt
                    rw [evalOp_mul, evalOp_ref, hGT1]
                    simp only [Bind.bind, Option.bind]
                    rw [evalOp_sub, hLog1, evalOp_ref, hY1]
                    rfl), stepStmts.nil]; rfl
            · simp only [Bool.false_eq_true, ↓reduceIte]
              rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp]; rfl), if_pos rfl,
                  stepStmts.cons_some (by
                    have hLog2 : evalOp (.log (.maximumFloat .real .scalarR (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [] "eps"))) u4₂ =
                        some (Tile.uop WithBot.realLog vMax) := by
                      unfold evalOp; unfold evalOp; simp [hGT2, hE2, vMax]
                    unfold stepStmt
                    rw [evalOp_mul, evalOp_ref, hGT2]
                    simp only [Bind.bind, Option.bind]
                    rw [evalOp_sub, hLog2, evalOp_ref, hY2]
                    rfl), stepStmts.nil]; rfl
          · let vL : Tile .real [BLOCK_SIZE] :=
              Tile.bop NumericDType.real.mul Broadcast.nil.consSame (Tile.uop WithBot.realExp vgt)
                (Tile.bop NumericDType.real.sub Broadcast.nil.consSame vgt vy)
            refine ⟨vL, ?_, ?_⟩
            · simp only [↓reduceIte]
              rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp]; rfl), if_neg Bool.false_ne_true,
                  stepStmts.cons_some (by simp only [stepStmt, evalOp, hGT1, hY1]; rfl), stepStmts.nil]
            · simp only [↓reduceIte]
              rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp]; rfl), if_neg Bool.false_ne_true,
                  stepStmts.cons_some (by simp only [stepStmt, evalOp, hGT2, hY2]; rfl), stepStmts.nil]
        obtain ⟨vLoss, hLStep1, hLStep2⟩ := hLossVal
        let u5₁ := u4₁.setReg "loss" .real [BLOCK_SIZE] vLoss
        let u5₂ := u4₂.setReg "loss" .real [BLOCK_SIZE] vLoss
        have hAg5 := hAg4.setReg "loss" .real [BLOCK_SIZE] vLoss
        have hTailEq : kldivOpsFwdTail2 y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction =
            [ (if log_target then
                Stmt.ifThenElse (.boolNot (.constBool true))
                  [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true")
                    (.sub NumericDType.real Broadcast.nil.consSame (.log (.maximumFloat .real .scalarR (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [] "eps"))) (.ref .real [BLOCK_SIZE] "y")))]
                  [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.exp (.ref .real [BLOCK_SIZE] "y_true"))
                    (.sub NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [BLOCK_SIZE] "y")))]
              else
                Stmt.ifThenElse (.boolNot (.constBool false))
                  [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true")
                    (.sub NumericDType.real Broadcast.nil.consSame (.log (.maximumFloat .real .scalarR (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [] "eps"))) (.ref .real [BLOCK_SIZE] "y")))]
                  [.assign .real [BLOCK_SIZE] "loss" (.mul NumericDType.real Broadcast.nil.consSame (.exp (.ref .real [BLOCK_SIZE] "y_true"))
                    (.sub NumericDType.real Broadcast.nil.consSame (.ref .real [BLOCK_SIZE] "y_true") (.ref .real [BLOCK_SIZE] "y")))]),
              Stmt.ifThenElse (.eq ComparableDType.nat Broadcast.nil (.constNat reduction) (.constNat 0))
                [.store .real [BLOCK_SIZE] (.ptr (.ptrAdd .scalarL (.ref .ptr [] "loss_ptr") (.castIntToNat (.ref .int [BLOCK_SIZE] "offsets"))))
                  (.ref .real [BLOCK_SIZE] "loss") (.mask (.ref .bool [BLOCK_SIZE] "mask"))]
                [.assign .real [BLOCK_SIZE] "loss" (.where (.ref .bool [BLOCK_SIZE] "mask") (.ref .real [BLOCK_SIZE] "loss") (.broadcast (.const 0.0) [BLOCK_SIZE])),
                 .assign .real [] "loss_sum" (.add NumericDType.real Broadcast.nil (.ref .real [] "loss_sum") (.reduceSum (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "loss")))] ] := by
          cases log_target <;> rfl
        rw [hTailEq, stepStmts.cons_some hLStep1, stepStmts.cons_some hLStep2]
        by_cases hred : reduction = 0
        · let lPtrV : Tile .ptr [BLOCK_SIZE] := ⟨fun i => (loss_ptr, pid * loss_stride + (cur + i.1.val))⟩
          have hL51 : u5₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * loss_stride)) := by simp [u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hL]
          have hO51 : u5₁.regs .int [BLOCK_SIZE] "offsets" = some offV := by simp [u5₁, u4₁, u3₁, u2₁, BlockState.setReg]
          have hLP1 := evalOp_ptrAdd_castIntToNat u5₁ "loss_ptr" "offsets" loss_ptr (pid * loss_stride) offV _ hL51 hO51 hOffNat
          have hLP2 := evalOp_ptrAdd_castIntToNat u5₂ "loss_ptr" "offsets" loss_ptr (pid * loss_stride) offV _
            (by rw [← hAg5.regs]; exact hL51) (by rw [← hAg5.regs]; exact hO51) hOffNat
          have hSt := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BLOCK_SIZE])
            (val := .ref .real [BLOCK_SIZE] "loss") (m := .ref .bool [BLOCK_SIZE] "mask")
            (pv := lPtrV) (vv := vLoss) (mv := maskV)
            (own := kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction pid) hAg5
            (by simp [BlockState.setReg]) (by rw [evalOp_ref, ← hAg5.regs]; simp [BlockState.setReg])
            (by simp [BlockState.setReg])
            (by rw [evalOp_ref, ← hAg5.regs]; simp [BlockState.setReg])
            hLP1 hLP2
            (fun i ha => by
              simp only [kldivOpsFwdOwn, hred, ↓reduceIte]
              exact ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)
          obtain ⟨u6₁, u6₂, hS1, hS2, hW1, hW2, hRegs6, hAg6⟩ := hSt
          have hCond : ∀ st, evalOp (.eq ComparableDType.nat Broadcast.nil (.constNat reduction) (.constNat 0)) st = some (Tile.scalar true) := fun st => by
            simp only [evalOp, Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
            apply tile_ext; intro i; cases i; simp [Tile.cop, hred]
          refine ⟨u6₁, u6₂, ls0, ?_, ?_, hW1, hW2, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · rw [stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (hCond u5₁), if_pos rfl, stepStmts.cons_some hS1, stepStmts.nil]), stepStmts.nil]
          · rw [stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (hCond u5₂), if_pos rfl, stepStmts.cons_some hS2, stepStmts.nil]), stepStmts.nil]
          · refine agreeOn_mono hAg6 fun r o h => ?_
            rcases h with hRead | ⟨h0, hr, col, hcol, ho⟩
            · exact Or.inl (Or.inl hRead)
            · by_cases hltC : col < cur
              · exact Or.inl (Or.inr ⟨h0, hr, col, by omega, ho⟩)
              · refine Or.inr ⟨(⟨col - cur, by omega⟩, PUnit.unit), ?_, ?_⟩
                · simp only [maskV, decide_eq_true_eq]; omega
                · simp only [lPtrV, Prod.mk.injEq]; exact ⟨hr.symm, by omega⟩
          · rw [hRegs6]; simp [BlockState.setReg, hY]
          · rw [hRegs6]; simp [BlockState.setReg, hG]
          · rw [hRegs6]; simp [BlockState.setReg, hL]
          · rw [hRegs6]; simp [BlockState.setReg, hBase]
          · rw [hRegs6]; simp [BlockState.setReg, hLS]
          · intro hl; obtain ⟨e, he⟩ := hEps hl
            exact ⟨e, by rw [hRegs6]; simp [BlockState.setReg, he]⟩
        · let vLossM : Tile .real [BLOCK_SIZE] :=
            Tile.select maskV vLoss ⟨fun _ => some 0.0⟩
          let ls1 : Tile .real [] :=
            Tile.bop NumericDType.real.add Broadcast.nil ls0 (Tile.reduceSum (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false vLossM)
          let u6₁ := (u5₁.setReg "loss" .real [BLOCK_SIZE] vLossM).setReg "loss_sum" .real [] ls1
          let u6₂ := (u5₂.setReg "loss" .real [BLOCK_SIZE] vLossM).setReg "loss_sum" .real [] ls1
          have hAg6 := (hAg5.setReg "loss" .real [BLOCK_SIZE] vLossM).setReg "loss_sum" .real [] ls1
          have hMask51 : u5₁.regs .bool [BLOCK_SIZE] "mask" = some maskV := by simp [u5₁, u4₁, u3₁, u2₁, BlockState.setReg]
          have hMask52 : u5₂.regs .bool [BLOCK_SIZE] "mask" = some maskV := by rw [← hAg5.regs]; exact hMask51
          have hLoss51 : u5₁.regs .real [BLOCK_SIZE] "loss" = some vLoss := by simp [u5₁, BlockState.setReg]
          have hLoss52 : u5₂.regs .real [BLOCK_SIZE] "loss" = some vLoss := by rw [← hAg5.regs]; exact hLoss51
          have hLS51 : (u5₁.setReg "loss" .real [BLOCK_SIZE] vLossM).regs .real [] "loss_sum" = some ls0 := by
            simp [u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hLS]
          have hLS52 : (u5₂.setReg "loss" .real [BLOCK_SIZE] vLossM).regs .real [] "loss_sum" = some ls0 := by
            rw [← (hAg5.setReg "loss" .real [BLOCK_SIZE] vLossM).regs]; exact hLS51
          have hCond : ∀ st, evalOp (.eq ComparableDType.nat Broadcast.nil (.constNat reduction) (.constNat 0)) st = some (Tile.scalar false) := fun st => by
            simp only [evalOp, Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
            apply tile_ext; intro i; cases i; exact decide_eq_false hred
          have hStepW : ∀ (u5 : BlockState),
              u5.regs .bool [BLOCK_SIZE] "mask" = some maskV →
              u5.regs .real [BLOCK_SIZE] "loss" = some vLoss →
              stepStmt (.assign .real [BLOCK_SIZE] "loss" (.where (.ref .bool [BLOCK_SIZE] "mask") (.ref .real [BLOCK_SIZE] "loss") (.broadcast (.const 0.0) [BLOCK_SIZE]))) u5 =
                some (u5.setReg "loss" .real [BLOCK_SIZE] vLossM) := by
            intro u5 hm hl
            simp only [stepStmt, evalOp, hm, hl, Bind.bind, Option.bind, Option.some.injEq]
            rfl
          have hStepS : ∀ (u5 : BlockState),
              (u5.setReg "loss" .real [BLOCK_SIZE] vLossM).regs .real [] "loss_sum" = some ls0 →
              stepStmt (.assign .real [] "loss_sum" (.add NumericDType.real Broadcast.nil (.ref .real [] "loss_sum") (.reduceSum (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "loss"))))
                (u5.setReg "loss" .real [BLOCK_SIZE] vLossM) =
                some ((u5.setReg "loss" .real [BLOCK_SIZE] vLossM).setReg "loss_sum" .real [] ls1) := by
            intro u5 hls
            have hR : (u5.setReg "loss" .real [BLOCK_SIZE] vLossM).regs .real [BLOCK_SIZE] "loss" = some vLossM := by simp [BlockState.setReg]
            have hRed : evalOp (.reduceSum (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "loss"))
                (u5.setReg "loss" .real [BLOCK_SIZE] vLossM) =
                some (Tile.reduceSum (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false vLossM) := by
              rw [evalOp_reduceSum, evalOp_ref, hR]; rfl
            have hEval : evalOp (.add NumericDType.real Broadcast.nil (.ref .real [] "loss_sum")
                (.reduceSum (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "loss")))
                (u5.setReg "loss" .real [BLOCK_SIZE] vLossM) = some ls1 := by
              unfold evalOp; unfold evalOp; unfold evalOp
              simp only [hls, hR, Bind.bind, Option.bind, Pure.pure]
              rfl
            unfold stepStmt
            rw [hEval]; rfl
          refine ⟨u6₁, u6₂, ls1, ?_, ?_, fun _ _ _ => rfl, fun _ _ _ => rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · rw [stepStmts.cons_some (by
              rw [stepStmt_ifThenElse_eq (hCond u5₁), if_neg Bool.false_ne_true]
              rw [stepStmts.cons_some (hStepW u5₁ hMask51 hLoss51), stepStmts.cons_some (hStepS u5₁ hLS51), stepStmts.nil]), stepStmts.nil]
          · rw [stepStmts.cons_some (by
              rw [stepStmt_ifThenElse_eq (hCond u5₂), if_neg Bool.false_ne_true]
              rw [stepStmts.cons_some (hStepW u5₂ hMask52 hLoss52), stepStmts.cons_some (hStepS u5₂ hLS52), stepStmts.nil]), stepStmts.nil]
          · refine agreeOn_mono hAg6 fun r o h => ?_
            rcases h with hR | ⟨h0, _⟩
            · exact Or.inl hR
            · exact absurd h0 hred
          · simp [u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hY]
          · simp [u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hG]
          · simp [u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hL]
          · simp [u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hBase]
          · simp [u6₁, BlockState.setReg]
          · intro hl; obtain ⟨e, he⟩ := hEps hl
            exact ⟨e, by simp [u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, he]⟩
      obtain ⟨u6₁, u6₂, ls1, hT1, hT2, hW1, hW2, hAg6, hY6, hG6, hL6, hBase6, hLS6, hEps6⟩ := hTail
      -- Combine the 4 prefix stmts + tail2 of loop body for s₁ and s₂
      have hBody : ∀ (u0 u6 : BlockState),
          u0.regs .int [] "i" = some (Tile.scalar (cur : Int)) →
          u0.regs .int [BLOCK_SIZE] "base_offsets" = some ⟨fun i => (i.1.val : Int)⟩ →
          evalOp (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "y_ptr") (.castIntToNat (.ref .int [BLOCK_SIZE] "offsets"))))
            (.maskOther (.ref .bool [BLOCK_SIZE] "mask") (.broadcast (.const 0.0) [BLOCK_SIZE])))
            ((u0.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV) = some vy →
          evalOp (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "gt_ptr") (.castIntToNat (.ref .int [BLOCK_SIZE] "offsets"))))
            (.maskOther (.ref .bool [BLOCK_SIZE] "mask") (.broadcast (.const 0.0) [BLOCK_SIZE])))
            (((u0.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV).setReg "y" .real [BLOCK_SIZE] vy) = some vgt →
          stepStmts (kldivOpsFwdTail2 y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction)
            ((((u0.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV).setReg "y" .real [BLOCK_SIZE] vy).setReg "y_true" .real [BLOCK_SIZE] vgt) = some u6 →
          stepStmts (kldivOpsFwdLoopBody y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction) u0 = some u6 := by
        intro u0 u6 hi hb hy hg ht
        have hSplit : kldivOpsFwdLoopBody y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction =
            (.assign .int [BLOCK_SIZE] "offsets" (.add NumericDType.int .scalarL (.ref .int [] "i") (.ref .int [BLOCK_SIZE] "base_offsets"))) ::
            (.assign .bool [BLOCK_SIZE] "mask" (.lt ComparableDType.int .scalarR (.ref .int [BLOCK_SIZE] "offsets") (.castNatToInt (.constNat n_cols)))) ::
            (.assign .real [BLOCK_SIZE] "y" (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "y_ptr") (.castIntToNat (.ref .int [BLOCK_SIZE] "offsets"))))
              (.maskOther (.ref .bool [BLOCK_SIZE] "mask") (.broadcast (.const 0.0) [BLOCK_SIZE])))) ::
            (.assign .real [BLOCK_SIZE] "y_true" (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "gt_ptr") (.castIntToNat (.ref .int [BLOCK_SIZE] "offsets"))))
              (.maskOther (.ref .bool [BLOCK_SIZE] "mask") (.broadcast (.const 0.0) [BLOCK_SIZE])))) ::
            kldivOpsFwdTail2 y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction := rfl
        rw [hSplit]
        have hS1 : stepStmt (.assign .int [BLOCK_SIZE] "offsets" (.add NumericDType.int .scalarL (.ref .int [] "i") (.ref .int [BLOCK_SIZE] "base_offsets"))) u0 =
            some (u0.setReg "offsets" .int [BLOCK_SIZE] offV) := by
          simp only [stepStmt, evalOp, hi, hb, Bind.bind, Option.bind, Option.some.injEq]
          congr 1
        have hS2 : stepStmt (.assign .bool [BLOCK_SIZE] "mask" (.lt ComparableDType.int .scalarR (.ref .int [BLOCK_SIZE] "offsets") (.castNatToInt (.constNat n_cols))))
            (u0.setReg "offsets" .int [BLOCK_SIZE] offV) =
            some ((u0.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV) := by
          simp only [stepStmt, evalOp, BlockState.setReg_same, Bind.bind, Option.bind, Option.some.injEq]
          congr 1; apply tile_ext; intro i
          simp only [maskV, offV, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
          change ((cur : Int) + (i.1.val : Int) < (n_cols : Int)) ↔ (cur + i.1.val < n_cols)
          omega
        rw [stepStmts.cons_some hS1, stepStmts.cons_some hS2]
        rw [stepStmts.cons_some (by simp only [stepStmt, hy]; rfl)]
        rw [stepStmts.cons_some (by simp only [stepStmt, hg]; rfl)]
        exact ht
      rw [hBody u0₁ u6₁ (by simp [u0₁, BlockState.setReg]) (by simp [u0₁, BlockState.setReg, hBase]) hvy1 hvgt1 hT1,
          hBody u0₂ u6₂ (by simp [u0₂, BlockState.setReg]) (by simp [u0₂, BlockState.setReg, ← hAg.regs, hBase]) hvy2 hvgt2 hT2]
      have hNextCast : (cur : Int) + (BLOCK_SIZE : Int) = ((cur + BLOCK_SIZE : Nat) : Int) := by omega
      rw [hNextCast]
      obtain ⟨F₁, F₂, lsF, hF1, hF2, hWF1, hWF2, hAgF, hLF, hLSF⟩ :=
        ih (n_cols - (cur + BLOCK_SIZE)) (by omega) (cur + BLOCK_SIZE) rfl u6₁ u6₂ ls1 hEps6 hAg6 hY6 hG6 hL6 hBase6 hLS6
      exact ⟨F₁, F₂, lsF, hF1, hF2,
        fun r o hnot => (hW1 r o hnot).trans (hWF1 r o hnot),
        fun r o hnot => (hW2 r o hnot).trans (hWF2 r o hnot),
        hAgF, hLF, hLSF⟩
    · have hgeI : (n_cols : Int) ≤ (cur : Int) := Int.ofNat_le.mpr (Nat.le_of_not_lt hlt)
      rw [stepForRangeIntAux_ge hBne hgeI, stepForRangeIntAux_ge hBne hgeI]
      refine ⟨s₁, s₂, ls0, rfl, rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        agreeOn_mono hAg fun r o h => ?_, hL, hLS⟩
      rcases h with hR | ⟨h0, hr, col, hcol, ho⟩
      · exact Or.inl hR
      · exact Or.inr ⟨h0, hr, col, by omega, ho⟩

/-- Row 2 (`kldiv_ops` forward): every written cell lies in `loss_ptr` within `[0, n_rows * loss_stride)`. -/
theorem kldiv_ops_forward_foot_inBounds
    (loss_ptr : RegionName) (loss_stride n_cols rows n_rows reduction : Nat)
    (hRows : rows ≤ n_rows)
    (hStride : if reduction = 0 then n_cols ≤ loss_stride else 0 < loss_stride)
    (idx : GridIndex ⟨[rows]⟩) (r : RegionName) (o : Nat)
    (ha : kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction (idx.toPids 0) (r, o)) :
    o < regionAlloc loss_ptr (n_rows * loss_stride) r := by
  have hpLt : idx.toPids 0 < n_rows := lt_of_lt_of_le (grid1_pid0_lt idx) hRows
  have hpS : (idx.toPids 0 + 1) * loss_stride ≤ n_rows * loss_stride := Nat.mul_le_mul_right loss_stride hpLt
  rw [Nat.add_mul, Nat.one_mul] at hpS
  by_cases hred : reduction = 0
  · simp only [kldivOpsFwdOwn, hred, ↓reduceIte] at ha hStride
    rcases ha with ⟨rfl, col, hcol, rfl⟩
    simp only [regionAlloc, ↓reduceIte]; omega
  · simp only [kldivOpsFwdOwn, hred, ↓reduceIte] at ha hStride
    rcases Prod.mk.inj ha with ⟨rfl, rfl⟩
    simp only [regionAlloc, ↓reduceIte]; omega

/-- Whole-grid structural theorem for `kldiv_ops` forward (`KldivOps.forwardKernel`) covering
all `log_target : Bool` and `reduction : Nat` modes over any 1D grid `⟨[rows]⟩`.
When `log_target = false`, the initial state must bind the scalar host parameter `"eps"`. -/
theorem kldiv_ops_forward_structural
    (y_ptr gt_ptr loss_ptr : RegionName) (y_stride gt_stride loss_stride n_cols BLOCK_SIZE rows n_rows : Nat)
    (log_target : Bool) (reduction : Nat)
    (hB : 0 < BLOCK_SIZE) (hRows : rows ≤ n_rows)
    (hStride : if reduction = 0 then n_cols ≤ loss_stride else 0 < loss_stride)
    (s : BlockState)
    (hEps : log_target = false → ∃ e, s.regs .real [] "eps" = some e) :
    GridStructural
      (forwardKernel y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction).toAlgKernel
      ⟨[rows]⟩
      (fun idx => kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction (idx.toPids 0))
      (fun idx => kldivOpsFwdRead y_ptr gt_ptr y_stride gt_stride n_cols (idx.toPids 0))
      (regionAlloc loss_ptr (n_rows * loss_stride))
      s := by
  let k := (forwardKernel y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction).toAlgKernel
  have hLock : ∀ (st₁ st₂ : BlockState),
      (log_target = false → ∃ e, st₁.regs .real [] "eps" = some e) →
      st₁.AgreeOn (fun r o => kldivOpsFwdRead y_ptr gt_ptr y_stride gt_stride n_cols (st₁.pids 0) (r, o)) st₂ →
      ∃ F₁ F₂,
        exec k st₁ = some F₁ ∧ exec k st₂ = some F₂ ∧
        BlockState.WriteWithin (kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction (st₁.pids 0)) st₁ F₁ ∧
        BlockState.WriteWithin (kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction (st₁.pids 0)) st₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction (st₁.pids 0) (r, o)) F₂ := by
    intro st₁ st₂ hEps1 hAg
    let pid := st₁.pids 0
    -- Preamble [0..9]
    have hPre : ∀ (st : BlockState), st.pids 0 = pid →
        ∃ s10, stepStmts (k.body.take 10) st = some s10 ∧
          s10.mem = st.mem ∧
          s10.regs .ptr [] "y_ptr" = some (Tile.scalar (y_ptr, pid * y_stride)) ∧
          s10.regs .ptr [] "gt_ptr" = some (Tile.scalar (gt_ptr, pid * gt_stride)) ∧
          s10.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * loss_stride)) ∧
          s10.regs .int [BLOCK_SIZE] "base_offsets" = some ⟨fun i => (i.1.val : Int)⟩ ∧
          s10.regs .real [] "loss_sum" = some (Tile.scalar (some 0.0)) ∧
          (∀ e, st.regs .real [] "eps" = some e → s10.regs .real [] "eps" = some e) := by
      intro st hp
      dsimp only [k, forwardKernel, forwardCallSignature,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take]
      iterate 10 rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      simp only [stepStmts.nil]
      refine ⟨_, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · simp only [BlockState.setReg,
          show ("y_ptr" : RegName) ≠ "loss_sum" by decide,
          show ("y_ptr" : RegName) ≠ "base_offsets" by decide,
          show ("y_ptr" : RegName) ≠ "loss_ptr" by decide,
          show ("y_ptr" : RegName) ≠ "gt_ptr" by decide, ↓reduceDIte, castTile, Option.some.injEq]
        apply tile_ext; intro i; cases i
        simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
          NumericDType.add, NumericDType.mul, Int.zero_add, Nat.zero_add, Prod.mk.injEq, true_and]
        rw [← Int.natCast_mul, Int.toNat_natCast]
      · simp only [BlockState.setReg,
          show ("gt_ptr" : RegName) ≠ "loss_sum" by decide,
          show ("gt_ptr" : RegName) ≠ "base_offsets" by decide,
          show ("gt_ptr" : RegName) ≠ "loss_ptr" by decide, ↓reduceDIte, castTile, Option.some.injEq]
        apply tile_ext; intro i; cases i
        simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
          NumericDType.add, NumericDType.mul, Int.zero_add, Nat.zero_add, Prod.mk.injEq, true_and]
        rw [← Int.natCast_mul, Int.toNat_natCast]
      · simp only [BlockState.setReg,
          show ("loss_ptr" : RegName) ≠ "loss_sum" by decide,
          show ("loss_ptr" : RegName) ≠ "base_offsets" by decide, ↓reduceDIte, castTile, Option.some.injEq]
        apply tile_ext; intro i; cases i
        simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
          NumericDType.add, NumericDType.mul, Int.zero_add, Nat.zero_add, Prod.mk.injEq, true_and]
        rw [← Int.natCast_mul, Int.toNat_natCast]
      · simp only [BlockState.setReg, show ("base_offsets" : RegName) ≠ "loss_sum" by decide, ↓reduceDIte, castTile]
      · simp only [BlockState.setReg_same]
      · intro e he; simp [BlockState.setReg, he]
    obtain ⟨s10₁, hP1, hm1, hY1, hG1, hL1, hBase1, hLS1, hEps10⟩ := hPre st₁ rfl
    obtain ⟨s10₂, hP2, hm2, _, _, _, _, _, _⟩ := hPre st₂ (by rw [← hAg.pids])
    have hPreEqMem : ∀ (st : BlockState),
        stepStmts (k.body.take 10) { st with mem := st₂.mem } =
          (stepStmts (k.body.take 10) st).map (fun u => { u with mem := st₂.mem }) := by
      intro st
      dsimp only [k, forwardKernel, forwardCallSignature,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take]
      iterate 20 rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
      simp only [stepStmts.nil]; rfl
    have hs10₂Eq : s10₂ = { s10₁ with mem := st₂.mem } := by
      have h := hPreEqMem st₁
      rw [← agreeOn_eq_with_mem hAg, hP2, hP1] at h
      exact Option.some.inj h
    have hAg10 : s10₁.AgreeOn (fun r o => kldivOpsFwdRead y_ptr gt_ptr y_stride gt_stride n_cols pid (r, o) ∨
        (reduction = 0 ∧ r = loss_ptr ∧ ∃ col, col < min 0 n_cols ∧ o = pid * loss_stride + col)) s10₂ := by
      rw [hs10₂Eq]
      refine ⟨fun r o h => ?_, rfl, rfl, rfl, rfl⟩
      rcases h with hR | ⟨_, _, col, hcol, _⟩
      · rw [hm1]; exact hAg.mem hR
      · omega
    have hEps10' : log_target = false → ∃ e, s10₁.regs .real [] "eps" = some e :=
      fun hl => let ⟨e, he⟩ := hEps1 hl; ⟨e, hEps10 e he⟩
    -- Loop [10]
    obtain ⟨s11₁, s11₂, lsF, hLoop1, hLoop2, hWL1, hWL2, hAg11, hL11, hLS11⟩ :=
      kldiv_ops_fwd_loop_lockstep y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE
        log_target reduction pid hB n_cols 0 (by omega) s10₁ s10₂ _ hEps10' hAg10 hY1 hG1 hL1 hBase1 hLS1
    -- Post-loop [11]: if reduction ≠ 0, store scalar loss_sum to loss_ptr
    let postStmt : Stmt :=
      .ifThen (.ne ComparableDType.nat Broadcast.nil (.constNat reduction) (.constNat 0))
        [.store .real [] (.ptr (.ref .ptr [] "loss_ptr")) (.ref .real [] "loss_sum") .none]
    have hPost : ∃ F₁ F₂,
        stepStmt postStmt s11₁ = some F₁ ∧
        stepStmt postStmt s11₂ = some F₂ ∧
        BlockState.WriteWithin (kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction pid) s11₁ F₁ ∧
        BlockState.WriteWithin (kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction pid) s11₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction pid (r, o)) F₂ := by
      by_cases hred : reduction = 0
      · have hCond : ∀ st, evalOp (.ne ComparableDType.nat Broadcast.nil (.constNat reduction) (.constNat 0)) st = some (Tile.scalar false) := fun st => by
          simp only [evalOp, Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
          apply tile_ext; intro i; cases i; simp [Tile.cop, hred]; rfl
        refine ⟨s11₁, s11₂, ?_, ?_, fun _ _ _ => rfl, fun _ _ _ => rfl, ?_⟩
        · rw [stepStmt_ifThen_eq (hCond s11₁), if_neg Bool.false_ne_true]
        · rw [stepStmt_ifThen_eq (hCond s11₂), if_neg Bool.false_ne_true]
        · refine agreeOn_mono hAg11 fun r o h => ?_
          simp only [kldivOpsFwdOwn, hred, ↓reduceIte] at h
          rcases h with ⟨hr, col, hcol, ho⟩
          exact Or.inr ⟨hred, hr, col, hcol, ho⟩
      · have hCond : ∀ st, evalOp (.ne ComparableDType.nat Broadcast.nil (.constNat reduction) (.constNat 0)) st = some (Tile.scalar true) := fun st => by
          simp only [evalOp, Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
          apply tile_ext; intro i; cases i; simp [Tile.cop, hred]
        have hSt := stepStmt_store_ptr_none_agree (dt := .real) (sh := [])
          (ptr := .ref .ptr [] "loss_ptr") (val := .ref .real [] "loss_sum")
          (pv := Tile.scalar (loss_ptr, pid * loss_stride)) (vv := lsF)
          (own := kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction pid) hAg11
          (by simp [hLS11]) (by simp [evalOp_ref, ← hAg11.regs, hLS11])
          (by simp [hL11]) (by simp [evalOp_ref, ← hAg11.regs, hL11])
          (fun i => by cases i; simp [kldivOpsFwdOwn, hred])
        obtain ⟨F₁, F₂, hS1, hS2, hW1, hW2, _, hAgF⟩ := hSt
        refine ⟨F₁, F₂, ?_, ?_, hW1, hW2, ?_⟩
        · rw [stepStmt_ifThen_eq (hCond s11₁), if_pos rfl, stepStmts.cons_some hS1, stepStmts.nil]
        · rw [stepStmt_ifThen_eq (hCond s11₂), if_pos rfl, stepStmts.cons_some hS2, stepStmts.nil]
        · refine agreeOn_mono hAgF fun r o h => ?_
          simp only [kldivOpsFwdOwn, hred, ↓reduceIte] at h
          exact Or.inr ⟨PUnit.unit, h.symm⟩
    obtain ⟨F₁, F₂, hPost1, hPost2, hWP1, hWP2, hAgF⟩ := hPost
    have hStitch : ∀ (st s10 s11 F : BlockState),
        stepStmts (k.body.take 10) st = some s10 →
        stepForRangeIntAux "i" 0 (n_cols : Int) BLOCK_SIZE
          (kldivOpsFwdLoopBody y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction) s10 = some s11 →
        stepStmt postStmt s11 = some F →
        exec k st = some F := by
      intro st s10 s11 F hP hL hPost
      have hSplit : k.body = k.body.take 10 ++ k.body.drop 10 := (List.take_append_drop 10 k.body).symm
      change stepStmts k.body st = some F
      rw [hSplit, stepStmts.append_some hP]
      have hD10 : k.body.drop 10 =
          (.forRangeInt "i" (.constInt 0) (.castNatToInt (.constNat n_cols)) (.constNat BLOCK_SIZE)
            (kldivOpsFwdLoopBody y_ptr gt_ptr loss_ptr y_stride gt_stride loss_stride n_cols BLOCK_SIZE log_target reduction)) ::
          [ postStmt ] := rfl
      rw [hD10, stepStmts.cons_some (by rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := n_cols) (stepV := BLOCK_SIZE) (by simp) (by simp [evalOp]) (by simp)]; exact hL)]
      rw [stepStmts.cons_some hPost, stepStmts.nil]
    exact ⟨F₁, F₂, hStitch st₁ s10₁ s11₁ F₁ hP1 hLoop1 hPost1, hStitch st₂ s10₂ s11₂ F₂ hP2 hLoop2 hPost2,
      fun r o hnot => ((congrFun (congrFun hm1 r) o).symm.trans (hWL1 r o hnot)).trans (hWP1 r o hnot),
      fun r o hnot => ((congrFun (congrFun hm2 r) o).symm.trans (hWL2 r o hnot)).trans (hWP2 r o hnot),
      hAgF⟩
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[rows]⟩),
      st.regs = s.regs →
      ProgramStructural k
        (kldivOpsFwdOwn loss_ptr loss_stride n_cols reduction (idx.toPids 0))
        (kldivOpsFwdRead y_ptr gt_ptr y_stride gt_stride n_cols (idx.toPids 0))
        (st.withGridIndex idx) := by
    intro st idx hregs
    exact ProgramStructural.ofLockstep fun st₁ st₂ hAg hp hr _ _ => by
      have hp0 : st₁.pids 0 = idx.toPids 0 := congrFun hp 0
      have hEps1 : log_target = false → ∃ e, st₁.regs .real [] "eps" = some e := by
        rw [hr, BlockState.withGridIndex_regs, hregs]; exact hEps
      rw [← hp0] at hAg ⊢
      exact hLock st₁ st₂ hEps1 hAg
  refine GridStructural.ofProgram (fun idx => hProg s idx rfl)
    (fun st idx F hregs _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (kldiv_ops_forward_foot_inBounds loss_ptr loss_stride n_cols rows n_rows reduction hRows hStride)
  · have hP := hProg st idx hregs
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · by_cases hred : reduction = 0
    · simp only [kldivOpsFwdOwn, hred, ↓reduceIte] at h₁ h₂ hStride
      rcases h₁ with ⟨_, col₁, hc1, ho1⟩
      rcases h₂ with ⟨_, col₂, hc2, ho2⟩
      exact hne (grid1_ext (strided_row_inj hc1 hc2 hStride (ho1.symm.trans ho2)).1)
    · simp only [kldivOpsFwdOwn, hred, ↓reduceIte, Prod.mk.injEq] at h₁ h₂ hStride
      have heq : i₁.toPids 0 * loss_stride = i₂.toPids 0 * loss_stride := h₁.2.symm.trans h₂.2
      exact hne (grid1_ext (Nat.eq_of_mul_eq_mul_right hStride heq))

/-- Output footprint owned by program `pid` in `KldivOps.backwardKernel`:
columns `0 ≤ col < n_cols` of row `pid` in `new_grads_ptr`. -/
def kldivOpsBwdOwn (new_grads_ptr : RegionName) (new_grads_stride n_cols pid : Nat) : WriteFootprint :=
  fun a => a.1 = new_grads_ptr ∧ ∃ col, col < n_cols ∧ a.2 = pid * new_grads_stride + col

/-- Tight per-program read domain of program `pid` in `KldivOps.backwardKernel`:
columns `0 ≤ col < n_cols` of row `pid` in `target_ptr`. -/
def kldivOpsBwdRead (target_ptr : RegionName) (target_stride n_cols pid : Nat) : WriteFootprint :=
  fun a => a.1 = target_ptr ∧ ∃ col, col < n_cols ∧ a.2 = pid * target_stride + col

private abbrev kldivOpsBwdLoopBody (log_target : Bool) (target_ptr new_grads_ptr : RegionName)
    (target_stride new_grads_stride n_cols BLOCK_SIZE : Nat) : List Stmt :=
  let tgt : BackwardTarget := if log_target then .logarithmic .fp32 else .ordinary .fp32
  match (backwardKernel tgt .fp32 target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE).toAlgKernel.body.drop 8 with
  | (.forRangeInt _ _ _ _ body) :: _ => body
  | _ => []

private theorem kldiv_ops_bwd_loop_lockstep (log_target : Bool)
    (target_ptr new_grads_ptr : RegionName) (target_stride new_grads_stride n_cols BLOCK_SIZE pid : Nat)
    (hB : 0 < BLOCK_SIZE) :
    ∀ (rem cur : Nat) (_ : rem = n_cols - cur) (s₁ s₂ : BlockState),
      s₁.AgreeOn (fun r o => kldivOpsBwdRead target_ptr target_stride n_cols pid (r, o) ∨
        (r = new_grads_ptr ∧ ∃ col, col < min cur n_cols ∧ o = pid * new_grads_stride + col)) s₂ →
      s₁.regs .ptr [] "target_ptr" = some (Tile.scalar (target_ptr, pid * target_stride)) →
      s₁.regs .ptr [] "new_grads_ptr" = some (Tile.scalar (new_grads_ptr, pid * new_grads_stride)) →
      ∃ F₁ F₂,
        stepForRangeIntAux "i" (cur : Int) (n_cols : Int) BLOCK_SIZE
          (kldivOpsBwdLoopBody log_target target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE) s₁ = some F₁ ∧
        stepForRangeIntAux "i" (cur : Int) (n_cols : Int) BLOCK_SIZE
          (kldivOpsBwdLoopBody log_target target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE) s₂ = some F₂ ∧
        BlockState.WriteWithin (kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols pid) s₁ F₁ ∧
        BlockState.WriteWithin (kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols pid) s₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols pid (r, o)) F₂ := by
  intro rem
  induction rem using Nat.strongRecOn with
  | ind rem ih =>
    intro cur hrem s₁ s₂ hAg hT hNG
    have hBne : BLOCK_SIZE ≠ 0 := Nat.ne_of_gt hB
    by_cases hlt : cur < n_cols
    · have hltI : (cur : Int) < (n_cols : Int) := Int.ofNat_lt.mpr hlt
      rw [stepForRangeIntAux_lt hBne hltI, stepForRangeIntAux_lt hBne hltI]
      let u0₁ := s₁.setReg "i" .int [] (Tile.scalar (cur : Int))
      let u0₂ := s₂.setReg "i" .int [] (Tile.scalar (cur : Int))
      let offV : Tile .int [BLOCK_SIZE] := ⟨fun i => (cur : Int) + (i.1.val : Int)⟩
      let maskV : Tile .bool [BLOCK_SIZE] := ⟨fun i => decide (cur + i.1.val < n_cols)⟩
      let u2₁ := (u0₁.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV
      let u2₂ := (u0₂.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV
      have hAg2 := ((hAg.setReg "i" .int [] (Tile.scalar (cur : Int))).setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV
      have hOffNat : ∀ i : TileIndex [BLOCK_SIZE], (offV.data i).toNat = cur + i.1.val := fun i => by
        show ((cur : Int) + (i.1.val : Int)).toNat = cur + i.1.val; omega
      let tPtrV : Tile .ptr [BLOCK_SIZE] := ⟨fun i => (target_ptr, pid * target_stride + (cur + i.1.val))⟩
      let gPtrV : Tile .ptr [BLOCK_SIZE] := ⟨fun i => (new_grads_ptr, pid * new_grads_stride + (cur + i.1.val))⟩
      have hT21 : u2₁.regs .ptr [] "target_ptr" = some (Tile.scalar (target_ptr, pid * target_stride)) := by simp [u2₁, u0₁, BlockState.setReg, hT]
      have hO21 : u2₁.regs .int [BLOCK_SIZE] "offsets" = some offV := by simp [u2₁, BlockState.setReg]
      have hTP1 := evalOp_ptrAdd_castIntToNat u2₁ "target_ptr" "offsets" target_ptr (pid * target_stride) offV _ hT21 hO21 hOffNat
      have hTP2 := evalOp_ptrAdd_castIntToNat u2₂ "target_ptr" "offsets" target_ptr (pid * target_stride) offV _
        (by rw [← hAg2.regs]; exact hT21) (by rw [← hAg2.regs]; exact hO21) hOffNat
      obtain ⟨vt, hvt1, hvt2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BLOCK_SIZE])
        (m := .ref .bool [BLOCK_SIZE] "mask") (pad := .zero) (pv := tPtrV) (mv := maskV) (ov := ⟨fun _ => some 0.0⟩)
        (oth := .broadcast (.const 0.0) [BLOCK_SIZE])
        hTP1 hTP2 (by simp [u2₁, BlockState.setReg]) (by rw [evalOp_ref, ← hAg2.regs]; simp [BlockState.setReg])
        (by simp) (by simp)
        (fun i ha => hAg2.mem (Or.inl ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩))
      let u3₁ := u2₁.setReg "target" .real [BLOCK_SIZE] vt
      let u3₂ := u2₂.setReg "target" .real [BLOCK_SIZE] vt
      have hAg3 := hAg2.setReg "target" .real [BLOCK_SIZE] vt
      let vRes : Tile .real [BLOCK_SIZE] :=
        if log_target then ⟨fun i => FloatDType.real.ofWithBot ((FloatDType.real.toWithBot ((Tile.uop WithBot.realExp vt).data i)).map (fun x => -x))⟩
        else Tile.bop NumericDType.real.mul Broadcast.scalarR vt ⟨fun _ => some (-1 : ℝ)⟩
      let u4₁ := u3₁.setReg "res" .real [BLOCK_SIZE] vRes
      let u4₂ := u3₂.setReg "res" .real [BLOCK_SIZE] vRes
      have hAg4 := hAg3.setReg "res" .real [BLOCK_SIZE] vRes
      have hNG41 : u4₁.regs .ptr [] "new_grads_ptr" = some (Tile.scalar (new_grads_ptr, pid * new_grads_stride)) := by simp [u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hNG]
      have hO41 : u4₁.regs .int [BLOCK_SIZE] "offsets" = some offV := by simp [u4₁, u3₁, u2₁, BlockState.setReg]
      have hGP1 := evalOp_ptrAdd_castIntToNat u4₁ "new_grads_ptr" "offsets" new_grads_ptr (pid * new_grads_stride) offV _ hNG41 hO41 hOffNat
      have hGP2 := evalOp_ptrAdd_castIntToNat u4₂ "new_grads_ptr" "offsets" new_grads_ptr (pid * new_grads_stride) offV _
        (by rw [← hAg4.regs]; exact hNG41) (by rw [← hAg4.regs]; exact hO41) hOffNat
      have hSt := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BLOCK_SIZE])
        (val := .ref .real [BLOCK_SIZE] "res") (m := .ref .bool [BLOCK_SIZE] "mask")
        (pv := gPtrV) (vv := vRes) (mv := maskV)
        (own := kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols pid) hAg4
        (by simp [BlockState.setReg]) (by rw [evalOp_ref, ← hAg4.regs]; simp [BlockState.setReg])
        (by simp [BlockState.setReg])
        (by rw [evalOp_ref, ← hAg4.regs]; simp [BlockState.setReg])
        hGP1 hGP2 (fun i ha => ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)
      obtain ⟨u5₁, u5₂, hS1, hS2, hW1, hW2, hRegs5, hAg5⟩ := hSt
      have hBody : ∀ (u0 u5 : BlockState),
          u0.regs .int [] "i" = some (Tile.scalar (cur : Int)) →
          evalOp (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "target_ptr") (.castIntToNat (.ref .int [BLOCK_SIZE] "offsets"))))
            (.maskOther (.ref .bool [BLOCK_SIZE] "mask") (.broadcast (.const 0.0) [BLOCK_SIZE])))
            ((u0.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV) = some vt →
          stepStmt (.store .real [BLOCK_SIZE] (.ptr (.ptrAdd .scalarL (.ref .ptr [] "new_grads_ptr") (.castIntToNat (.ref .int [BLOCK_SIZE] "offsets"))))
            (.ref .real [BLOCK_SIZE] "res") (.mask (.ref .bool [BLOCK_SIZE] "mask")))
            ((((u0.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV).setReg "target" .real [BLOCK_SIZE] vt).setReg "res" .real [BLOCK_SIZE] vRes) = some u5 →
          stepStmts (kldivOpsBwdLoopBody log_target target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE) u0 = some u5 := by
        intro u0 u5 hi hld hst
        cases log_target <;> (
          dsimp only [kldivOpsBwdLoopBody]
          simp only [Bool.false_eq_true, ↓reduceIte]
          dsimp only [backwardKernel, backwardCallSignature, OrdinaryTarget.storage, MathStorage.storage,
            ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
            ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
            ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
            ComputeDType.eraseDType, Except.bind, bind, List.drop]
          rw [stepStmts.cons_some (by
            have h1 : stepStmt (.assign .int [BLOCK_SIZE] "offsets" (.add NumericDType.int .scalarL (.ref .int [] "i") (.castNatToInt (.arange BLOCK_SIZE)))) u0 =
                some (u0.setReg "offsets" .int [BLOCK_SIZE] offV) := by
              simp only [stepStmt, evalOp, hi, Bind.bind, Option.bind, Option.some.injEq]
              congr 1
            exact h1)]
          rw [stepStmts.cons_some (by
            have h2 : stepStmt (.assign .bool [BLOCK_SIZE] "mask" (.lt ComparableDType.int .scalarR (.ref .int [BLOCK_SIZE] "offsets") (.castNatToInt (.constNat n_cols))))
                (u0.setReg "offsets" .int [BLOCK_SIZE] offV) =
                some ((u0.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV) := by
              simp only [stepStmt, evalOp, BlockState.setReg_same, Bind.bind, Option.bind, Option.some.injEq]
              congr 1; apply tile_ext; intro i
              simp only [maskV, offV, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
                ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
              change ((cur : Int) + (i.1.val : Int) < (n_cols : Int)) ↔ (cur + i.1.val < n_cols)
              omega
            exact h2)]
          rw [stepStmts.cons_some (by simp only [stepStmt, hld]; rfl)]
          rw [stepStmts.cons_some (s' := ((((u0.setReg "offsets" .int [BLOCK_SIZE] offV).setReg "mask" .bool [BLOCK_SIZE] maskV).setReg "target" .real [BLOCK_SIZE] vt).setReg "res" .real [BLOCK_SIZE] vRes)) (by
            unfold stepStmt evalOp
            simp [vRes, Tile.bop, Tile.uop, Broadcast.leftIndex, Broadcast.rightIndex])]
          rw [stepStmts.cons_some hst, stepStmts.nil])
      rw [hBody u0₁ u5₁ (by simp [u0₁, BlockState.setReg]) hvt1 hS1,
          hBody u0₂ u5₂ (by simp [u0₂, BlockState.setReg]) hvt2 hS2]
      have hNextCast : (cur : Int) + (BLOCK_SIZE : Int) = ((cur + BLOCK_SIZE : Nat) : Int) := by omega
      rw [hNextCast]
      have hAg5' : u5₁.AgreeOn (fun r o => kldivOpsBwdRead target_ptr target_stride n_cols pid (r, o) ∨
          (r = new_grads_ptr ∧ ∃ col, col < min (cur + BLOCK_SIZE) n_cols ∧ o = pid * new_grads_stride + col)) u5₂ := by
        refine agreeOn_mono hAg5 fun r o h => ?_
        rcases h with hR | ⟨hr, col, hcol, ho⟩
        · exact Or.inl (Or.inl hR)
        · by_cases hltC : col < cur
          · exact Or.inl (Or.inr ⟨hr, col, by omega, ho⟩)
          · refine Or.inr ⟨(⟨col - cur, by omega⟩, PUnit.unit), ?_, ?_⟩
            · simp only [maskV, decide_eq_true_eq]; omega
            · simp only [gPtrV, Prod.mk.injEq]; exact ⟨hr.symm, by omega⟩
      obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hAgF⟩ :=
        ih (n_cols - (cur + BLOCK_SIZE)) (by omega) (cur + BLOCK_SIZE) rfl u5₁ u5₂ hAg5'
          (by rw [hRegs5]; simp [BlockState.setReg, hT])
          (by rw [hRegs5]; simp [BlockState.setReg, hNG])
      exact ⟨F₁, F₂, hF1, hF2,
        fun r o hnot => (hW1 r o hnot).trans (hWF1 r o hnot),
        fun r o hnot => (hW2 r o hnot).trans (hWF2 r o hnot), hAgF⟩
    · have hgeI : (n_cols : Int) ≤ (cur : Int) := Int.ofNat_le.mpr (Nat.le_of_not_lt hlt)
      rw [stepForRangeIntAux_ge hBne hgeI, stepForRangeIntAux_ge hBne hgeI]
      refine ⟨s₁, s₂, rfl, rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        agreeOn_mono hAg fun r o h => ?_⟩
      rcases h with ⟨hr, col, hcol, ho⟩
      exact Or.inr ⟨hr, col, by omega, ho⟩

/-- Row 2 (`kldiv_ops` backward): every written cell lies in `new_grads_ptr` within `[0, n_rows * new_grads_stride)`. -/
theorem kldiv_ops_backward_foot_inBounds
    (new_grads_ptr : RegionName) (new_grads_stride n_cols rows n_rows : Nat)
    (hRows : rows ≤ n_rows) (hStride : n_cols ≤ new_grads_stride)
    (idx : GridIndex ⟨[rows]⟩) (r : RegionName) (o : Nat)
    (ha : kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols (idx.toPids 0) (r, o)) :
    o < regionAlloc new_grads_ptr (n_rows * new_grads_stride) r := by
  have hpLt : idx.toPids 0 < n_rows := lt_of_lt_of_le (grid1_pid0_lt idx) hRows
  have hpS : (idx.toPids 0 + 1) * new_grads_stride ≤ n_rows * new_grads_stride := Nat.mul_le_mul_right new_grads_stride hpLt
  rw [Nat.add_mul, Nat.one_mul] at hpS
  rcases ha with ⟨rfl, col, hcol, rfl⟩
  simp only [regionAlloc, ↓reduceIte]; omega

/-- Whole-grid structural theorem for `kldiv_ops` backward (`KldivOps.backwardKernel`, FP32,
both `log_target = false` and `log_target = true`) over any 1D grid `⟨[rows]⟩`. -/
theorem kldiv_ops_backward_structural (log_target : Bool)
    (target_ptr new_grads_ptr : RegionName) (target_stride new_grads_stride n_cols BLOCK_SIZE rows n_rows : Nat)
    (hB : 0 < BLOCK_SIZE) (hRows : rows ≤ n_rows) (hStride : n_cols ≤ new_grads_stride) (s : BlockState) :
    let tgt : BackwardTarget := if log_target then .logarithmic .fp32 else .ordinary .fp32
    GridStructural
      (backwardKernel tgt .fp32 target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE).toAlgKernel
      ⟨[rows]⟩
      (fun idx => kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols (idx.toPids 0))
      (fun idx => kldivOpsBwdRead target_ptr target_stride n_cols (idx.toPids 0))
      (regionAlloc new_grads_ptr (n_rows * new_grads_stride))
      s := by
  intro tgt
  let k := (backwardKernel tgt .fp32 target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE).toAlgKernel
  have hLock : ∀ (st₁ st₂ : BlockState),
      st₁.AgreeOn (fun r o => kldivOpsBwdRead target_ptr target_stride n_cols (st₁.pids 0) (r, o)) st₂ →
      ∃ F₁ F₂,
        exec k st₁ = some F₁ ∧ exec k st₂ = some F₂ ∧
        BlockState.WriteWithin (kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols (st₁.pids 0)) st₁ F₁ ∧
        BlockState.WriteWithin (kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols (st₁.pids 0)) st₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols (st₁.pids 0) (r, o)) F₂ := by
    intro st₁ st₂ hAg
    let pid := st₁.pids 0
    have hPre : ∀ (st : BlockState), st.pids 0 = pid →
        ∃ s8, stepStmts (k.body.take 8) st = some s8 ∧ s8.mem = st.mem ∧
          s8.regs .ptr [] "target_ptr" = some (Tile.scalar (target_ptr, pid * target_stride)) ∧
          s8.regs .ptr [] "new_grads_ptr" = some (Tile.scalar (new_grads_ptr, pid * new_grads_stride)) := by
      intro st hp
      cases log_target <;> (
        dsimp only [k, tgt]
        simp only [Bool.false_eq_true, ↓reduceIte]
        dsimp only [backwardKernel, backwardCallSignature, OrdinaryTarget.storage, MathStorage.storage,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.take]
        iterate 8 rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        simp only [stepStmts.nil]
        refine ⟨_, rfl, rfl, ?_, ?_⟩
        · simp only [BlockState.setReg,
            show ("target_ptr" : RegName) ≠ "mask" by decide,
            show ("target_ptr" : RegName) ≠ "offsets" by decide,
            show ("target_ptr" : RegName) ≠ "new_grads_ptr" by decide, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i; cases i
          simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            NumericDType.add, NumericDType.mul, Int.zero_add, Nat.zero_add, Prod.mk.injEq, true_and]
          rw [← Int.natCast_mul, Int.toNat_natCast]
        · simp only [BlockState.setReg,
            show ("new_grads_ptr" : RegName) ≠ "mask" by decide,
            show ("new_grads_ptr" : RegName) ≠ "offsets" by decide, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i; cases i
          simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            NumericDType.add, NumericDType.mul, Int.zero_add, Nat.zero_add, Prod.mk.injEq, true_and]
          rw [← Int.natCast_mul, Int.toNat_natCast])
    obtain ⟨s8₁, hP1, hm1, hT1, hNG1⟩ := hPre st₁ rfl
    obtain ⟨s8₂, hP2, hm2, _, _⟩ := hPre st₂ (by rw [← hAg.pids])
    have hPreEqMem : ∀ (st : BlockState),
        stepStmts (k.body.take 8) { st with mem := st₂.mem } =
          (stepStmts (k.body.take 8) st).map (fun u => { u with mem := st₂.mem }) := by
      intro st
      cases log_target <;> (
        dsimp only [k, tgt]
        simp only [Bool.false_eq_true, ↓reduceIte]
        dsimp only [backwardKernel, backwardCallSignature, OrdinaryTarget.storage, MathStorage.storage,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.take]
        iterate 16 rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        simp only [stepStmts.nil]; rfl)
    have hs8₂Eq : s8₂ = { s8₁ with mem := st₂.mem } := by
      have h := hPreEqMem st₁
      rw [← agreeOn_eq_with_mem hAg, hP2, hP1] at h
      exact Option.some.inj h
    have hAg8 : s8₁.AgreeOn (fun r o => kldivOpsBwdRead target_ptr target_stride n_cols pid (r, o) ∨
        (r = new_grads_ptr ∧ ∃ col, col < min 0 n_cols ∧ o = pid * new_grads_stride + col)) s8₂ := by
      rw [hs8₂Eq]
      refine ⟨fun r o h => ?_, rfl, rfl, rfl, rfl⟩
      rcases h with hR | ⟨_, col, hcol, _⟩
      · rw [hm1]; exact hAg.mem hR
      · omega
    obtain ⟨F₁, F₂, hL1, hL2, hW1, hW2, hAgF⟩ :=
      kldiv_ops_bwd_loop_lockstep log_target target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE pid
        hB n_cols 0 (by omega) s8₁ s8₂ hAg8 hT1 hNG1
    have hStitch : ∀ (st s8 F : BlockState),
        stepStmts (k.body.take 8) st = some s8 →
        stepForRangeIntAux "i" 0 (n_cols : Int) BLOCK_SIZE
          (kldivOpsBwdLoopBody log_target target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE) s8 = some F →
        exec k st = some F := by
      intro st s8 F hP hL
      have hSplit : k.body = k.body.take 8 ++ k.body.drop 8 := (List.take_append_drop 8 k.body).symm
      change stepStmts k.body st = some F
      rw [hSplit, stepStmts.append_some hP]
      have hD8 : k.body.drop 8 =
          [ .forRangeInt "i" (.constInt 0) (.castNatToInt (.constNat n_cols)) (.constNat BLOCK_SIZE)
              (kldivOpsBwdLoopBody log_target target_ptr new_grads_ptr target_stride new_grads_stride n_cols BLOCK_SIZE) ] := by
        cases log_target <;> rfl
      rw [hD8, stepStmts.cons_some (by rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := n_cols) (stepV := BLOCK_SIZE) (by simp) (by simp [evalOp]) (by simp)]; exact hL), stepStmts.nil]
    exact ⟨F₁, F₂, hStitch st₁ s8₁ F₁ hP1 hL1, hStitch st₂ s8₂ F₂ hP2 hL2,
      fun r o hnot => (congrFun (congrFun hm1 r) o).symm.trans (hW1 r o hnot),
      fun r o hnot => (congrFun (congrFun hm2 r) o).symm.trans (hW2 r o hnot), hAgF⟩
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[rows]⟩),
      ProgramStructural k
        (kldivOpsBwdOwn new_grads_ptr new_grads_stride n_cols (idx.toPids 0))
        (kldivOpsBwdRead target_ptr target_stride n_cols (idx.toPids 0))
        (st.withGridIndex idx) := by
    intro st idx
    exact ProgramStructural.ofLockstep fun st₁ st₂ hAg hp _ _ _ => by
      have hp0 : st₁.pids 0 = idx.toPids 0 := congrFun hp 0
      rw [← hp0] at hAg ⊢
      exact hLock st₁ st₂ hAg
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (kldiv_ops_backward_foot_inBounds new_grads_ptr new_grads_stride n_cols rows n_rows hRows hStride)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, col₁, hc1, ho1⟩
    rcases h₂ with ⟨_, col₂, hc2, ho2⟩
    exact hne (grid1_ext (strided_row_inj hc1 hc2 hStride (ho1.symm.trans ho2)).1)

end KldivOpsRow

/-! ## Section 3: `kldiv_triton` (Row 3)

Covers `KldivTriton.forwardTemplateKernel` (all `logTarget : Bool` and `reduction : Nat`) and
`KldivTriton.backwardTemplateKernel` (all `logTarget : Bool`).
- Forward (`reduction = 0`): program `pid` writes `(loss_ptr, pid * so + col)` for `col < N`
  (disjointness premise `N ≤ so`).
- Forward (`reduction ≠ 0`): each block iteration writes a reduced scalar to `loss_ptr` and
  advances `loss_ptr += 1`, so program `pid` writes `(loss_ptr, pid * so + blk)` for
  `blk < (N + B - 1) / B` (disjointness premise `(N + B - 1) / B ≤ so`).
- Backward: program `pid` reads `target_ptr` at `pid * st + col` (`col < N`) and writes
  `input_ptr` at `pid * so + col` (`col < N`; disjointness premise `N ≤ so`). -/

section KldivTritonRow
open VeriTile.Bench.Repairs.KldivTriton

/-- Exact `toAlgorithm?` projection for `kldiv_triton` forward across all `logTarget` and `reduction`. -/
theorem kldiv_triton_forward_toAlgorithm_ok
    (y_ptr gt_ptr loss_ptr : RegionName) (sy st so N B : Nat)
    (logTarget : Bool) (reduction : Nat) :
    (forwardTemplateKernel y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction).toAlgorithm? =
      .ok (forwardTemplateKernel y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction).toAlgKernel := by
  cases logTarget <;> rfl

/-- Exact `toAlgorithm?` projection for `kldiv_triton` backward across all `logTarget`. -/
theorem kldiv_triton_backward_toAlgorithm_ok
    (input_ptr target_ptr : RegionName) (so st N B : Nat) (logTarget : Bool) :
    (backwardTemplateKernel input_ptr target_ptr so st N B logTarget).toAlgorithm? =
      .ok (backwardTemplateKernel input_ptr target_ptr so st N B logTarget).toAlgKernel := by
  cases logTarget <;> rfl

def kldivTritonFwdOwn (loss_ptr : RegionName) (so N B reduction pid : Nat) : WriteFootprint :=
  fun cell =>
    if reduction = 0 then
      cell.1 = loss_ptr ∧ ∃ col, col < N ∧ cell.2 = pid * so + col
    else
      cell.1 = loss_ptr ∧ ∃ blk, blk < (N + B - 1) / B ∧ cell.2 = pid * so + blk

def kldivTritonFwdRead (y_ptr gt_ptr : RegionName) (sy st N pid : Nat) : WriteFootprint :=
  fun cell =>
    (cell.1 = y_ptr ∧ ∃ col, col < N ∧ cell.2 = pid * sy + col) ∨
    (cell.1 = gt_ptr ∧ ∃ col, col < N ∧ cell.2 = pid * st + col)

private def kldivTritonFwdLoopBody (y_ptr gt_ptr loss_ptr : RegionName) (sy st so N B : Nat)
    (logTarget : Bool) (reduction : Nat) : List Stmt :=
  match (forwardTemplateKernel y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction).toAlgKernel.body.drop 5 with
  | (.forRangeInt _ _ _ _ body) :: _ => body
  | _ => []

private def kldivTritonFwdTail2 (y_ptr gt_ptr loss_ptr : RegionName) (sy st so N B : Nat)
    (logTarget : Bool) (reduction : Nat) : List Stmt :=
  (kldivTritonFwdLoopBody y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction).drop 4

private theorem kldiv_triton_fwd_loop_lockstep
    (y_ptr gt_ptr loss_ptr : RegionName) (sy st so N B : Nat)
    (logTarget : Bool) (reduction pid : Nat) (hB : 0 < B) :
    ∀ (rem blk : Nat) (_ : rem = N - blk * B) (s₁ s₂ : BlockState),
      s₁.AgreeOn (fun r o => kldivTritonFwdRead y_ptr gt_ptr sy st N pid (r, o) ∨
        (if reduction = 0 then
          r = loss_ptr ∧ ∃ col, col < min (blk * B) N ∧ o = pid * so + col
        else
          r = loss_ptr ∧ ∃ b, b < min blk ((N + B - 1) / B) ∧ o = pid * so + b)) s₂ →
      s₁.regs .ptr [] "y_ptr" = some (Tile.scalar (y_ptr, pid * sy)) →
      s₁.regs .ptr [] "gt_ptr" = some (Tile.scalar (gt_ptr, pid * st)) →
      s₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * so + if reduction = 0 then 0 else blk)) →
      s₁.regs .int [B] "base_offsets" = some ⟨fun i => (i.1.val : Int)⟩ →
      ∃ F₁ F₂,
        stepForRangeIntAux "i" ((blk * B : Nat) : Int) (N : Int) B
          (kldivTritonFwdLoopBody y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction) s₁ = some F₁ ∧
        stepForRangeIntAux "i" ((blk * B : Nat) : Int) (N : Int) B
          (kldivTritonFwdLoopBody y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction) s₂ = some F₂ ∧
        BlockState.WriteWithin (kldivTritonFwdOwn loss_ptr so N B reduction pid) s₁ F₁ ∧
        BlockState.WriteWithin (kldivTritonFwdOwn loss_ptr so N B reduction pid) s₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivTritonFwdOwn loss_ptr so N B reduction pid (r, o)) F₂ := by
  intro rem
  induction rem using Nat.strong_induction_on with
  | h rem ih =>
    intro blk hrem s₁ s₂ hAg hY hG hL hBase
    have hBne : B ≠ 0 := Nat.ne_of_gt hB
    by_cases hlt : blk * B < N
    · have hltI : ((blk * B : Nat) : Int) < (N : Int) := Int.ofNat_lt.mpr hlt
      rw [stepForRangeIntAux_lt hBne hltI, stepForRangeIntAux_lt hBne hltI]
      let cur := blk * B
      let u0₁ := s₁.setReg "i" .int [] (Tile.scalar (cur : Int))
      let u0₂ := s₂.setReg "i" .int [] (Tile.scalar (cur : Int))
      let offV : Tile .int [B] := ⟨fun i => (cur : Int) + (i.1.val : Int)⟩
      let maskV : Tile .bool [B] := ⟨fun i => decide (cur + i.1.val < N)⟩
      let u2₁ := (u0₁.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV
      let u2₂ := (u0₂.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV
      have hAg2 := ((hAg.setReg "i" .int [] (Tile.scalar (cur : Int))).setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV
      have hOffNat : ∀ i : TileIndex [B], (offV.data i).toNat = cur + i.1.val := fun i => by
        show ((cur : Int) + (i.1.val : Int)).toNat = cur + i.1.val; omega
      let yPtrV : Tile .ptr [B] := ⟨fun i => (y_ptr, pid * sy + (cur + i.1.val))⟩
      let gPtrV : Tile .ptr [B] := ⟨fun i => (gt_ptr, pid * st + (cur + i.1.val))⟩
      have hY21 : u2₁.regs .ptr [] "y_ptr" = some (Tile.scalar (y_ptr, pid * sy)) := by simp [u2₁, u0₁, BlockState.setReg, hY]
      have hO21 : u2₁.regs .int [B] "offsets" = some offV := by simp [u2₁, BlockState.setReg]
      have hYP1 := evalOp_ptrAdd_castIntToNat u2₁ "y_ptr" "offsets" y_ptr (pid * sy) offV _ hY21 hO21 hOffNat
      have hYP2 := evalOp_ptrAdd_castIntToNat u2₂ "y_ptr" "offsets" y_ptr (pid * sy) offV _
        (by rw [← hAg2.regs]; exact hY21) (by rw [← hAg2.regs]; exact hO21) hOffNat
      obtain ⟨vy, hvy1, hvy2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [B])
        (m := .ref .bool [B] "mask") (pad := .zero) (pv := yPtrV) (mv := maskV) (ov := ⟨fun _ => some 0.0⟩)
        (oth := .broadcast (.const 0.0) [B])
        hYP1 hYP2 (by simp [u2₁, BlockState.setReg]) (by rw [evalOp_ref, ← hAg2.regs]; simp [BlockState.setReg])
        (by simp) (by simp)
        (fun i ha => hAg2.mem (Or.inl (Or.inl ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)))
      let u3₁ := u2₁.setReg "y" .real [B] vy
      let u3₂ := u2₂.setReg "y" .real [B] vy
      have hAg3 := hAg2.setReg "y" .real [B] vy
      have hG31 : u3₁.regs .ptr [] "gt_ptr" = some (Tile.scalar (gt_ptr, pid * st)) := by simp [u3₁, u2₁, u0₁, BlockState.setReg, hG]
      have hO31 : u3₁.regs .int [B] "offsets" = some offV := by simp [u3₁, u2₁, BlockState.setReg]
      have hGP1 := evalOp_ptrAdd_castIntToNat u3₁ "gt_ptr" "offsets" gt_ptr (pid * st) offV _ hG31 hO31 hOffNat
      have hGP2 := evalOp_ptrAdd_castIntToNat u3₂ "gt_ptr" "offsets" gt_ptr (pid * st) offV _
        (by rw [← hAg3.regs]; exact hG31) (by rw [← hAg3.regs]; exact hO31) hOffNat
      obtain ⟨vgt, hvgt1, hvgt2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [B])
        (m := .ref .bool [B] "mask") (pad := .zero) (pv := gPtrV) (mv := maskV) (ov := ⟨fun _ => some 0.0⟩)
        (oth := .broadcast (.const 0.0) [B])
        hGP1 hGP2 (by simp [u3₁, u2₁, BlockState.setReg]) (by rw [evalOp_ref, ← hAg3.regs]; simp [BlockState.setReg])
        (by simp) (by simp)
        (fun i ha => hAg3.mem (Or.inl (Or.inr ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)))
      let u4₁ := u3₁.setReg "y_true" .real [B] vgt
      let u4₂ := u3₂.setReg "y_true" .real [B] vgt
      have hAg4 : u4₁.AgreeOn _ u4₂ := hAg3.setReg "y_true" .real [B] vgt
      -- Step opaque FP loss computation (`if not log_target ... else ...`)
      have hLossBlock : ∃ vLoss : Tile .real [B],
          stepStmt (kldivTritonFwdTail2 y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction).head! u4₁ =
            some (u4₁.setReg "loss" .real [B] vLoss) ∧
          stepStmt (kldivTritonFwdTail2 y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction).head! u4₂ =
            some (u4₂.setReg "loss" .real [B] vLoss) := by
        have hY4 : ∃ v, evalOp (.ref .real [B] "y") u4₁ = some v := ⟨vy, by simp [u4₁, u3₁, BlockState.setReg]⟩
        have hG4 : ∃ v, evalOp (.ref .real [B] "y_true") u4₁ = some v := ⟨vgt, by simp [u4₁, BlockState.setReg]⟩
        cases logTarget
        · obtain ⟨v1, h1a, h1b, hAg1⟩ := stepStmt_assign_opaque_agree "loss"
            (.mul NumericDType.real Broadcast.nil.consSame (.ref .real [B] "y_true")
              (.sub NumericDType.real Broadcast.nil.consSame (.log (.ref .real [B] "y_true")) (.ref .real [B] "y")))
            hAg4 (evalOp_ex_mul hG4 (evalOp_ex_sub (evalOp_ex_log hG4) hY4))
          have hL1 : ∃ v, evalOp (.ref .real [B] "loss") (u4₁.setReg "loss" .real [B] v1) = some v := ⟨v1, by simp [BlockState.setReg]⟩
          have hG1 : ∃ v, evalOp (.ref .real [B] "y_true") (u4₁.setReg "loss" .real [B] v1) = some v := ⟨vgt, by simp [u4₁, BlockState.setReg]⟩
          obtain ⟨v2, h2a, h2b, _⟩ := stepStmt_assign_opaque_agree "loss"
            (.where (.eq ComparableDType.real .scalarR (.ref .real [B] "y_true") (.const 0.0))
              (.broadcast (.const 0.0) [B]) (.ref .real [B] "loss"))
            hAg1 (evalOp_ex_where (evalOp_ex_eq hG1 evalOp_ex_const) (evalOp_ex_broadcast [B] evalOp_ex_const) hL1)
          have hOver : ∀ u : BlockState, ((u.setReg "loss" .real [B] v1).setReg "loss" .real [B] v2) = u.setReg "loss" .real [B] v2 := by
            intro u; cases u; simp only [BlockState.setReg, BlockState.mk.injEq, true_and, and_true]
            funext dt sh nm; by_cases hnm : nm = "loss" <;> simp [hnm]
          refine ⟨v2, ?_, ?_⟩
          · change stepStmt (.ifThenElse (.boolNot (.constBool false)) _ _) u4₁ = _
            rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp]; rfl), if_pos rfl,
                stepStmts.cons_some (by exact h1a), stepStmts.cons_some (by exact h2a), stepStmts.nil, hOver]
          · change stepStmt (.ifThenElse (.boolNot (.constBool false)) _ _) u4₂ = _
            rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp]; rfl), if_pos rfl,
                stepStmts.cons_some (by exact h1b), stepStmts.cons_some (by exact h2b), stepStmts.nil, hOver]
        · obtain ⟨v1, h1a, h1b, _⟩ := stepStmt_assign_opaque_agree "loss"
            (.mul NumericDType.real Broadcast.nil.consSame (.exp (.ref .real [B] "y_true"))
              (.sub NumericDType.real Broadcast.nil.consSame (.ref .real [B] "y_true") (.ref .real [B] "y")))
            hAg4 (evalOp_ex_mul (evalOp_ex_exp hG4) (evalOp_ex_sub hG4 hY4))
          refine ⟨v1, ?_, ?_⟩
          · change stepStmt (.ifThenElse (.boolNot (.constBool true)) _ _) u4₁ = _
            rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp]; rfl), if_neg Bool.false_ne_true,
                stepStmts.cons_some (by exact h1a), stepStmts.nil]
          · change stepStmt (.ifThenElse (.boolNot (.constBool true)) _ _) u4₂ = _
            rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp]; rfl), if_neg Bool.false_ne_true,
                stepStmts.cons_some (by exact h1b), stepStmts.nil]
      obtain ⟨vLoss, hLB1, hLB2⟩ := hLossBlock
      let u5₁ := u4₁.setReg "loss" .real [B] vLoss
      let u5₂ := u4₂.setReg "loss" .real [B] vLoss
      have hAg5 : u5₁.AgreeOn _ u5₂ := hAg4.setReg "loss" .real [B] vLoss
      -- Step `loss = tl.where(mask, loss, 0.0)`
      obtain ⟨vLossM, hWM1, hWM2, hAg6⟩ := stepStmt_assign_opaque_agree "loss"
        (.where (.ref .bool [B] "mask") (.ref .real [B] "loss") (.broadcast (.const 0.0) [B]))
        hAg5 (evalOp_ex_where ⟨maskV, by simp [u5₁, u4₁, u3₁, u2₁, BlockState.setReg]⟩
          ⟨vLoss, by simp [u5₁, BlockState.setReg]⟩ (evalOp_ex_broadcast [B] evalOp_ex_const))
      let u6₁ := u5₁.setReg "loss" .real [B] vLossM
      let u6₂ := u5₂.setReg "loss" .real [B] vLossM
      -- Branch on `reduction == 0`
      have hBranch : ∃ u7₁ u7₂,
          stepStmts (kldivTritonFwdTail2 y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction) u4₁ = some u7₁ ∧
          stepStmts (kldivTritonFwdTail2 y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction) u4₂ = some u7₂ ∧
          BlockState.WriteWithin (kldivTritonFwdOwn loss_ptr so N B reduction pid) u4₁ u7₁ ∧
          BlockState.WriteWithin (kldivTritonFwdOwn loss_ptr so N B reduction pid) u4₂ u7₂ ∧
          u7₁.AgreeOn (fun r o => kldivTritonFwdRead y_ptr gt_ptr sy st N pid (r, o) ∨
            (if reduction = 0 then
              r = loss_ptr ∧ ∃ col, col < min ((blk + 1) * B) N ∧ o = pid * so + col
            else
              r = loss_ptr ∧ ∃ b, b < min (blk + 1) ((N + B - 1) / B) ∧ o = pid * so + b)) u7₂ ∧
          u7₁.regs .ptr [] "y_ptr" = some (Tile.scalar (y_ptr, pid * sy)) ∧
          u7₁.regs .ptr [] "gt_ptr" = some (Tile.scalar (gt_ptr, pid * st)) ∧
          u7₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * so + if reduction = 0 then 0 else blk + 1)) ∧
          u7₁.regs .int [B] "base_offsets" = some ⟨fun i => (i.1.val : Int)⟩ := by
        have hTailSplit : kldivTritonFwdTail2 y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction =
            (kldivTritonFwdTail2 y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction).head! ::
            (.assign .real [B] "loss" (.where (.ref .bool [B] "mask") (.ref .real [B] "loss") (.broadcast (.const 0.0) [B]))) ::
            [ .ifThenElse (.eq ComparableDType.nat Broadcast.nil (.constNat reduction) (.constNat 0))
                [ .store .real [B] (.ptr (.ptrAdd .scalarL (.ref .ptr [] "loss_ptr") (.castIntToNat (.ref .int [B] "offsets"))))
                    (.ref .real [B] "loss") (.mask (.ref .bool [B] "mask")) ]
                [ .assign .real [] "scalar_loss_value" (.reduceSum (shape := [B]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [B] "loss")),
                  .store .real [] (.ptr (.ref .ptr [] "loss_ptr")) (.ref .real [] "scalar_loss_value") .none,
                  .assign .ptr [] "loss_ptr" (.ptrAdd Broadcast.nil (.ref .ptr [] "loss_ptr") (.constNat 1)) ] ] := by
          cases logTarget <;> rfl
        by_cases hred : reduction = 0
        · have hL61 : u6₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * so)) := by
            simp [u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hL, hred]
          have hO61 : u6₁.regs .int [B] "offsets" = some offV := by simp [u6₁, u5₁, u4₁, u3₁, u2₁, BlockState.setReg]
          let lPtrV : Tile .ptr [B] := ⟨fun i => (loss_ptr, pid * so + (cur + i.1.val))⟩
          have hLP1 := evalOp_ptrAdd_castIntToNat u6₁ "loss_ptr" "offsets" loss_ptr (pid * so) offV _ hL61 hO61 hOffNat
          have hLP2 := evalOp_ptrAdd_castIntToNat u6₂ "loss_ptr" "offsets" loss_ptr (pid * so) offV _
            (by rw [← hAg6.regs]; exact hL61) (by rw [← hAg6.regs]; exact hO61) hOffNat
          have hSt := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [B])
            (val := .ref .real [B] "loss") (m := .ref .bool [B] "mask")
            (pv := lPtrV) (vv := vLossM) (mv := maskV)
            (own := kldivTritonFwdOwn loss_ptr so N B reduction pid) hAg6
            (by simp [BlockState.setReg]) (by rw [evalOp_ref, ← hAg6.regs]; simp [BlockState.setReg])
            (by simp [u5₁, u4₁, u3₁, u2₁, BlockState.setReg])
            (by rw [evalOp_ref, ← hAg6.regs]; simp [u5₁, u4₁, u3₁, u2₁, BlockState.setReg])
            hLP1 hLP2 (fun i ha => by simp only [kldivTritonFwdOwn, hred, ↓reduceIte]; exact ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)
          obtain ⟨u7₁, u7₂, hS1, hS2, hW1, hW2, hRegs7, hAg7⟩ := hSt
          have hCond : ∀ st, evalOp (.eq ComparableDType.nat Broadcast.nil (.constNat reduction) (.constNat 0)) st = some (Tile.scalar true) := fun st => by
            simp only [evalOp, Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
            apply tile_ext; intro i; cases i; simp [Tile.cop, hred]
          refine ⟨u7₁, u7₂, ?_, ?_, hW1, hW2, ?_, ?_, ?_, ?_, ?_⟩
          · rw [hTailSplit, stepStmts.cons_some hLB1, stepStmts.cons_some (by exact hWM1), stepStmts.cons_some (by
              rw [stepStmt_ifThenElse_eq (hCond u6₁), if_pos rfl, stepStmts.cons_some hS1, stepStmts.nil]), stepStmts.nil]
          · rw [hTailSplit, stepStmts.cons_some hLB2, stepStmts.cons_some (by exact hWM2), stepStmts.cons_some (by
              rw [stepStmt_ifThenElse_eq (hCond u6₂), if_pos rfl, stepStmts.cons_some hS2, stepStmts.nil]), stepStmts.nil]
          · refine agreeOn_mono hAg7 fun r o h => ?_
            simp only [hred, ↓reduceIte] at h ⊢
            rcases h with hR | ⟨hr, col, hcol, ho⟩
            · exact Or.inl (Or.inl hR)
            · by_cases hltC : col < cur
              · exact Or.inl (Or.inr ⟨hr, col, by omega, ho⟩)
              · refine Or.inr ⟨(⟨col - cur, by simp only [cur] at *; rw [Nat.add_mul, Nat.one_mul] at hcol; omega⟩, PUnit.unit), ?_, ?_⟩
                · simp only [maskV, decide_eq_true_eq]; omega
                · simp only [lPtrV, Prod.mk.injEq]; exact ⟨hr.symm, by omega⟩
          · rw [hRegs7]; simp [u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hY]
          · rw [hRegs7]; simp [u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hG]
          · rw [hRegs7]; simp only [hred, ↓reduceIte, Nat.add_zero]; exact hL61
          · rw [hRegs7]; simp [u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hBase]
        · have hBlkLt : blk < (N + B - 1) / B := by
            have h1 : (blk + 1) * B ≤ N + B - 1 := by rw [Nat.add_mul, Nat.one_mul]; omega
            have h2 : blk + 1 ≤ (N + B - 1) / B := (Nat.le_div_iff_mul_le hB).mpr h1
            omega
          obtain ⟨vs, hRS1, hRS2, hAg6a⟩ := stepStmt_assign_opaque_agree "scalar_loss_value"
            (.reduceSum (shape := [B]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [B] "loss"))
            hAg6 (evalOp_ex_reduceSum (sh := [B]) ⟨0, Nat.zero_lt_one⟩ false ⟨vLossM, by simp [BlockState.setReg]⟩)
            (by unfold Op.SafeAt; simp [Op.SafeAt])
          let u6a₁ := u6₁.setReg "scalar_loss_value" .real [] vs
          let u6a₂ := u6₂.setReg "scalar_loss_value" .real [] vs
          have hAg6a' : u6a₁.AgreeOn _ u6a₂ := hAg6a
          have hL6a1 : u6a₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * so + blk)) := by
            simp [u6a₁, u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hL, hred]
          have hSt := stepStmt_store_ptr_none_agree (dt := .real) (sh := [])
            (ptr := .ref .ptr [] "loss_ptr") (val := .ref .real [] "scalar_loss_value")
            (pv := Tile.scalar (loss_ptr, pid * so + blk)) (vv := vs)
            (own := kldivTritonFwdOwn loss_ptr so N B reduction pid) hAg6a'
            (by simp [u6a₁, BlockState.setReg]) (by rw [evalOp_ref, ← hAg6a'.regs]; simp [u6a₁, BlockState.setReg])
            (by simp [hL6a1]) (by rw [evalOp_ref, ← hAg6a'.regs]; simp [hL6a1])
            (fun i => by cases i; simp only [kldivTritonFwdOwn, hred, ↓reduceIte, Tile.scalar_data]; exact ⟨trivial, blk, hBlkLt, rfl⟩)
          obtain ⟨u6b₁, u6b₂, hS1, hS2, hW1, hW2, hRegs6b, hAg6b⟩ := hSt
          have hL6b1 : u6b₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * so + blk)) := by
            rw [hRegs6b]; exact hL6a1
          have hAdv : evalOp (.ptrAdd Broadcast.nil (.ref .ptr [] "loss_ptr") (.constNat 1)) u6b₁ =
              some (Tile.scalar (loss_ptr, pid * so + (blk + 1))) := by
            simp only [evalOp, hL6b1, Bind.bind, Option.bind, Option.some.injEq]
            apply tile_ext; intro i; cases i
            simp only [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data, Prod.mk.injEq, true_and]; omega
          obtain ⟨hA1, hA2, hAg7⟩ := stepStmt_pureAssign_agree "loss_ptr"
            (.ptrAdd Broadcast.nil (.ref .ptr [] "loss_ptr") (.constNat 1)) hAg6b hAdv
          have hCond : ∀ st, evalOp (.eq ComparableDType.nat Broadcast.nil (.constNat reduction) (.constNat 0)) st = some (Tile.scalar false) := fun st => by
            simp only [evalOp, Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
            apply tile_ext; intro i; cases i; exact decide_eq_false hred
          refine ⟨u6b₁.setReg "loss_ptr" .ptr [] (Tile.scalar (loss_ptr, pid * so + (blk + 1))),
                  u6b₂.setReg "loss_ptr" .ptr [] (Tile.scalar (loss_ptr, pid * so + (blk + 1))),
                  ?_, ?_, hW1, hW2, ?_, ?_, ?_, ?_, ?_⟩
          · rw [hTailSplit, stepStmts.cons_some hLB1, stepStmts.cons_some (by exact hWM1), stepStmts.cons_some (by
              rw [stepStmt_ifThenElse_eq (hCond u6₁), if_neg Bool.false_ne_true,
                  stepStmts.cons_some (by exact hRS1), stepStmts.cons_some (by exact hS1), stepStmts.cons_some (by exact hA1), stepStmts.nil]), stepStmts.nil]
          · rw [hTailSplit, stepStmts.cons_some hLB2, stepStmts.cons_some (by exact hWM2), stepStmts.cons_some (by
              rw [stepStmt_ifThenElse_eq (hCond u6₂), if_neg Bool.false_ne_true,
                  stepStmts.cons_some (by exact hRS2), stepStmts.cons_some (by exact hS2), stepStmts.cons_some (by exact hA2), stepStmts.nil]), stepStmts.nil]
          · refine agreeOn_mono hAg7 fun r o h => ?_
            simp only [hred, ↓reduceIte] at h ⊢
            rcases h with hR | ⟨hr, b, hb, ho⟩
            · exact Or.inl (Or.inl hR)
            · by_cases hltB : b < blk
              · exact Or.inl (Or.inr ⟨hr, b, by omega, ho⟩)
              · refine Or.inr ⟨PUnit.unit, ?_⟩
                simp only [Tile.scalar_data, Prod.mk.injEq]; exact ⟨hr.symm, by omega⟩
          · simp [BlockState.setReg, hRegs6b, u6a₁, u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, hY]
          · simp [BlockState.setReg, hRegs6b, u6a₁, u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, hG]
          · simp [BlockState.setReg, hred]
          · simp [BlockState.setReg, hRegs6b, u6a₁, u6₁, u5₁, u4₁, u3₁, u2₁, u0₁, hBase]
      obtain ⟨u7₁, u7₂, hT1, hT2, hW1, hW2, hAg7, hY7, hG7, hL7, hBase7⟩ := hBranch
      have hBody : ∀ (u0 u7 : BlockState),
          u0.regs .int [] "i" = some (Tile.scalar (cur : Int)) →
          u0.regs .int [B] "base_offsets" = some ⟨fun i => (i.1.val : Int)⟩ →
          evalOp (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "y_ptr") (.castIntToNat (.ref .int [B] "offsets"))))
            (.maskOther (.ref .bool [B] "mask") (.broadcast (.const 0.0) [B])))
            ((u0.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV) = some vy →
          evalOp (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "gt_ptr") (.castIntToNat (.ref .int [B] "offsets"))))
            (.maskOther (.ref .bool [B] "mask") (.broadcast (.const 0.0) [B])))
            (((u0.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV).setReg "y" .real [B] vy) = some vgt →
          stepStmts (kldivTritonFwdTail2 y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction)
            ((((u0.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV).setReg "y" .real [B] vy).setReg "y_true" .real [B] vgt) = some u7 →
          stepStmts (kldivTritonFwdLoopBody y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction) u0 = some u7 := by
        intro u0 u7 hi hb hy hg ht
        have hSplit : kldivTritonFwdLoopBody y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction =
            (.assign .int [B] "offsets" (.add NumericDType.int .scalarL (.ref .int [] "i") (.ref .int [B] "base_offsets"))) ::
            (.assign .bool [B] "mask" (.lt ComparableDType.int .scalarR (.ref .int [B] "offsets") (.constInt (N : Int)))) ::
            (.assign .real [B] "y" (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "y_ptr") (.castIntToNat (.ref .int [B] "offsets"))))
              (.maskOther (.ref .bool [B] "mask") (.broadcast (.const 0.0) [B])))) ::
            (.assign .real [B] "y_true" (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "gt_ptr") (.castIntToNat (.ref .int [B] "offsets"))))
              (.maskOther (.ref .bool [B] "mask") (.broadcast (.const 0.0) [B])))) ::
            kldivTritonFwdTail2 y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction := by
          cases logTarget <;> rfl
        rw [hSplit]
        have hS1 : stepStmt (.assign .int [B] "offsets" (.add NumericDType.int .scalarL (.ref .int [] "i") (.ref .int [B] "base_offsets"))) u0 =
            some (u0.setReg "offsets" .int [B] offV) := by
          simp only [stepStmt, evalOp, hi, hb, Bind.bind, Option.bind, Option.some.injEq]; congr 1
        have hS2 : stepStmt (.assign .bool [B] "mask" (.lt ComparableDType.int .scalarR (.ref .int [B] "offsets") (.constInt (N : Int))))
            (u0.setReg "offsets" .int [B] offV) =
            some ((u0.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV) := by
          simp only [stepStmt, evalOp, BlockState.setReg_same, Bind.bind, Option.bind, Option.some.injEq]
          congr 1; apply tile_ext; intro i
          simp only [maskV, offV, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            ComparableDType.lt, decide_eq_decide]
          change ((cur : Int) + (i.1.val : Int) < (N : Int)) ↔ (cur + i.1.val < N); omega
        rw [stepStmts.cons_some hS1, stepStmts.cons_some hS2,
            stepStmts.cons_some (by simp only [stepStmt, hy]; rfl),
            stepStmts.cons_some (by simp only [stepStmt, hg]; rfl)]
        exact ht
      rw [hBody u0₁ u7₁ (by simp [u0₁, BlockState.setReg]) (by simp [u0₁, BlockState.setReg, hBase]) hvy1 hvgt1 hT1,
          hBody u0₂ u7₂ (by simp [u0₂, BlockState.setReg]) (by simp [u0₂, BlockState.setReg, ← hAg.regs, hBase]) hvy2 hvgt2 hT2]
      have hNextCast : ((blk * B : Nat) : Int) + (B : Int) = (((blk + 1) * B : Nat) : Int) := by
        rw [Nat.add_mul, Nat.one_mul]; push_cast; omega
      rw [hNextCast]
      have hRemLt : N - (blk + 1) * B < rem := by
        rw [hrem, Nat.add_mul, Nat.one_mul]; omega
      obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hAgF⟩ :=
        ih (N - (blk + 1) * B) hRemLt (blk + 1) rfl u7₁ u7₂ hAg7 hY7 hG7 hL7 hBase7
      exact ⟨F₁, F₂, hF1, hF2,
        fun r o hnot => (hW1 r o hnot).trans (hWF1 r o hnot),
        fun r o hnot => (hW2 r o hnot).trans (hWF2 r o hnot), hAgF⟩
    · have hgeI : (N : Int) ≤ ((blk * B : Nat) : Int) := Int.ofNat_le.mpr (Nat.le_of_not_lt hlt)
      rw [stepForRangeIntAux_ge hBne hgeI, stepForRangeIntAux_ge hBne hgeI]
      refine ⟨s₁, s₂, rfl, rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        agreeOn_mono hAg fun r o h => Or.inr ?_⟩
      by_cases hred : reduction = 0
      · simp only [kldivTritonFwdOwn, hred, ↓reduceIte] at h ⊢
        rcases h with ⟨hr, col, hcol, ho⟩
        exact ⟨hr, col, by omega, ho⟩
      · simp only [kldivTritonFwdOwn, hred, ↓reduceIte] at h ⊢
        rcases h with ⟨hr, b, hb, ho⟩
        have hCdivLe : (N + B - 1) / B ≤ blk := by
          cases N with
          | zero => simp [Nat.div_eq_of_lt (by omega : B - 1 < B)]
          | succ n =>
            have hlt2 : n + 1 + B - 1 < (blk + 1) * B := by rw [Nat.add_mul, Nat.one_mul]; omega
            have hdiv : (n + 1 + B - 1) / B < blk + 1 := (Nat.div_lt_iff_lt_mul hB).mpr hlt2
            omega
        exact ⟨hr, b, by omega, ho⟩

/-- Row 3 (`kldiv_triton` forward): every written cell lies in `loss_ptr` within `[0, n_rows * so)`. -/
theorem kldiv_triton_forward_foot_inBounds
    (loss_ptr : RegionName) (so N B rows n_rows reduction : Nat)
    (hRows : rows ≤ n_rows) (hStride : (if reduction = 0 then N else (N + B - 1) / B) ≤ so)
    (idx : GridIndex ⟨[rows]⟩) (r : RegionName) (o : Nat)
    (ha : kldivTritonFwdOwn loss_ptr so N B reduction (idx.toPids 0) (r, o)) :
    o < regionAlloc loss_ptr (n_rows * so) r := by
  have hpLt : idx.toPids 0 < n_rows := lt_of_lt_of_le (grid1_pid0_lt idx) hRows
  have hpS : (idx.toPids 0 + 1) * so ≤ n_rows * so := Nat.mul_le_mul_right so hpLt
  rw [Nat.add_mul, Nat.one_mul] at hpS
  by_cases hred : reduction = 0
  · simp only [kldivTritonFwdOwn, hred, ↓reduceIte] at ha hStride
    rcases ha with ⟨rfl, col, hcol, rfl⟩
    simp only [regionAlloc, ↓reduceIte]; omega
  · simp only [kldivTritonFwdOwn, hred, ↓reduceIte] at ha hStride
    rcases ha with ⟨rfl, blk, hblk, rfl⟩
    simp only [regionAlloc, ↓reduceIte]; omega

/-- Whole-grid structural theorem for `kldiv_triton` forward (`KldivTriton.forwardTemplateKernel`,
all `logTarget : Bool` and `reduction : Nat`) over any 1D grid `⟨[rows]⟩`. -/
theorem kldiv_triton_forward_structural
    (y_ptr gt_ptr loss_ptr : RegionName) (sy st so N B rows n_rows : Nat)
    (logTarget : Bool) (reduction : Nat)
    (hB : 0 < B) (hRows : rows ≤ n_rows) (hStride : (if reduction = 0 then N else (N + B - 1) / B) ≤ so) (s : BlockState) :
    GridStructural
      (forwardTemplateKernel y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction).toAlgKernel
      ⟨[rows]⟩
      (fun idx => kldivTritonFwdOwn loss_ptr so N B reduction (idx.toPids 0))
      (fun idx => kldivTritonFwdRead y_ptr gt_ptr sy st N (idx.toPids 0))
      (regionAlloc loss_ptr (n_rows * so))
      s := by
  let k := (forwardTemplateKernel y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction).toAlgKernel
  have hLock : ∀ (st₁ st₂ : BlockState),
      st₁.AgreeOn (fun r o => kldivTritonFwdRead y_ptr gt_ptr sy st N (st₁.pids 0) (r, o)) st₂ →
      ∃ F₁ F₂,
        exec k st₁ = some F₁ ∧ exec k st₂ = some F₂ ∧
        BlockState.WriteWithin (kldivTritonFwdOwn loss_ptr so N B reduction (st₁.pids 0)) st₁ F₁ ∧
        BlockState.WriteWithin (kldivTritonFwdOwn loss_ptr so N B reduction (st₁.pids 0)) st₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivTritonFwdOwn loss_ptr so N B reduction (st₁.pids 0) (r, o)) F₂ := by
    intro st₁ st₂ hAg
    let pid := st₁.pids 0
    have hPre : ∀ (bs : BlockState), bs.pids 0 = pid →
        ∃ s5, stepStmts (k.body.take 5) bs = some s5 ∧ s5.mem = bs.mem ∧
          s5.regs .ptr [] "y_ptr" = some (Tile.scalar (y_ptr, pid * sy)) ∧
          s5.regs .ptr [] "gt_ptr" = some (Tile.scalar (gt_ptr, pid * st)) ∧
          s5.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * so)) ∧
          s5.regs .int [B] "base_offsets" = some ⟨fun i => (i.1.val : Int)⟩ := by
      intro bs hp
      cases logTarget <;> (
        dsimp only [k, forwardTemplateKernel, forwardSignature,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.take]
        iterate 5 rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        simp only [stepStmts.nil]
        refine ⟨_, rfl, rfl, ?_, ?_, ?_, ?_⟩
        · simp only [BlockState.setReg,
            show ("y_ptr" : RegName) ≠ "base_offsets" by decide,
            show ("y_ptr" : RegName) ≠ "loss_ptr" by decide,
            show ("y_ptr" : RegName) ≠ "gt_ptr" by decide, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i; cases i
          simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            NumericDType.mul, Nat.zero_add, Prod.mk.injEq, true_and]
          rw [← Int.natCast_mul, Int.toNat_natCast]
        · simp only [BlockState.setReg,
            show ("gt_ptr" : RegName) ≠ "base_offsets" by decide,
            show ("gt_ptr" : RegName) ≠ "loss_ptr" by decide, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i; cases i
          simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            NumericDType.mul, Nat.zero_add, Prod.mk.injEq, true_and]
          rw [← Int.natCast_mul, Int.toNat_natCast]
        · simp only [BlockState.setReg,
            show ("loss_ptr" : RegName) ≠ "base_offsets" by decide, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i; cases i
          simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            NumericDType.mul, Nat.zero_add, Prod.mk.injEq, true_and]
          rw [← Int.natCast_mul, Int.toNat_natCast]
        · simp only [BlockState.setReg, ↓reduceDIte, castTile])
    obtain ⟨s5₁, hP1, hm1, hY1, hG1, hL1, hBase1⟩ := hPre st₁ rfl
    obtain ⟨s5₂, hP2, hm2, _, _, _, _⟩ := hPre st₂ (by rw [← hAg.pids])
    have hPreSafe : Stmt.TraceSafeList (fun _ => 0) (k.body.take 5) st₁ := by
      cases logTarget <;> simp [k, forwardTemplateKernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind,
        List.take, Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt, stepStmt, evalOp]
    have hPreMem2 : ∀ u₂, stepStmts (k.body.take 5) st₂ = some u₂ → u₂.mem = st₂.mem := fun u₂ hu => by
      rw [hP2] at hu; cases hu; exact hm2
    obtain ⟨s5₂', hP2', hAg5, _⟩ := stepStmts_pure_agree (k.body.take 5) hAg hP1 hPreSafe hm1 hPreMem2
    have hs5Eq : s5₂' = s5₂ := Option.some.inj (hP2'.symm.trans hP2)
    rw [hs5Eq] at hAg5
    have hAg5' : s5₁.AgreeOn (fun r o => kldivTritonFwdRead y_ptr gt_ptr sy st N pid (r, o) ∨
        (if reduction = 0 then
          r = loss_ptr ∧ ∃ col, col < min (0 * B) N ∧ o = pid * so + col
        else
          r = loss_ptr ∧ ∃ b, b < min 0 ((N + B - 1) / B) ∧ o = pid * so + b)) s5₂ := by
      refine agreeOn_mono hAg5 fun r o h => ?_
      rcases h with hR | hW
      · exact hR
      · by_cases hred : reduction = 0 <;> (simp only [hred, ↓reduceIte] at hW; rcases hW with ⟨_, _, hc, _⟩; omega)
    have hL1' : s5₁.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss_ptr, pid * so + if reduction = 0 then 0 else 0)) := by
      simpa using hL1
    obtain ⟨F₁, F₂, hL1F, hL2F, hW1, hW2, hAgF⟩ :=
      kldiv_triton_fwd_loop_lockstep y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction pid hB
        N 0 (by simp) s5₁ s5₂ hAg5' hY1 hG1 hL1' hBase1
    have hStitch : ∀ (bs s5 F : BlockState),
        stepStmts (k.body.take 5) bs = some s5 →
        stepForRangeIntAux "i" ((0 * B : Nat) : Int) (N : Int) B
          (kldivTritonFwdLoopBody y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction) s5 = some F →
        exec k bs = some F := by
      intro bs s5 F hP hL
      have hSplit : k.body = k.body.take 5 ++ k.body.drop 5 := (List.take_append_drop 5 k.body).symm
      change stepStmts k.body bs = some F
      rw [hSplit, stepStmts.append_some hP]
      have hD5 : k.body.drop 5 =
          [ .forRangeInt "i" (.constInt 0) (.constInt (N : Int)) (.constNat B)
              (kldivTritonFwdLoopBody y_ptr gt_ptr loss_ptr sy st so N B logTarget reduction) ] := by
        cases logTarget <;> rfl
      rw [hD5, stepStmts.cons_some (by
        rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := N) (stepV := B) (by simp) (by simp) (by simp)]
        simpa using hL), stepStmts.nil]
    exact ⟨F₁, F₂, hStitch st₁ s5₁ F₁ hP1 hL1F, hStitch st₂ s5₂ F₂ hP2 hL2F,
      fun r o hnot => (congrFun (congrFun hm1 r) o).symm.trans (hW1 r o hnot),
      fun r o hnot => (congrFun (congrFun hm2 r) o).symm.trans (hW2 r o hnot), hAgF⟩
  have hProg : ∀ (bs : BlockState) (idx : GridIndex ⟨[rows]⟩),
      ProgramStructural k
        (kldivTritonFwdOwn loss_ptr so N B reduction (idx.toPids 0))
        (kldivTritonFwdRead y_ptr gt_ptr sy st N (idx.toPids 0))
        (bs.withGridIndex idx) := by
    intro bs idx
    exact ProgramStructural.ofLockstep fun st₁ st₂ hAg hp _ _ _ => by
      have hp0 : st₁.pids 0 = idx.toPids 0 := congrFun hp 0
      rw [← hp0] at hAg ⊢
      exact hLock st₁ st₂ hAg
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun bs idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (kldiv_triton_forward_foot_inBounds loss_ptr so N B rows n_rows reduction hRows hStride)
  · have hP := hProg bs idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · by_cases hred : reduction = 0
    · simp only [kldivTritonFwdOwn, hred, ↓reduceIte] at h₁ h₂
      simp only [hred, ↓reduceIte] at hStride
      rcases h₁ with ⟨_, c1, hc1, ho1⟩; rcases h₂ with ⟨_, c2, hc2, ho2⟩
      exact hne (grid1_ext (strided_row_inj hc1 hc2 hStride (ho1.symm.trans ho2)).1)
    · simp only [kldivTritonFwdOwn, hred, ↓reduceIte] at h₁ h₂
      simp only [hred, ↓reduceIte] at hStride
      rcases h₁ with ⟨_, b1, hb1, ho1⟩; rcases h₂ with ⟨_, b2, hb2, ho2⟩
      exact hne (grid1_ext (strided_row_inj hb1 hb2 hStride (ho1.symm.trans ho2)).1)

def kldivTritonBwdOwn (input_ptr : RegionName) (so N pid : Nat) : WriteFootprint :=
  fun cell => cell.1 = input_ptr ∧ ∃ col, col < N ∧ cell.2 = pid * so + col

def kldivTritonBwdRead (target_ptr : RegionName) (st N pid : Nat) : WriteFootprint :=
  fun cell => cell.1 = target_ptr ∧ ∃ col, col < N ∧ cell.2 = pid * st + col

private def kldivTritonBwdLoopBody (input_ptr target_ptr : RegionName) (so st N B : Nat)
    (logTarget : Bool) : List Stmt :=
  match (backwardTemplateKernel input_ptr target_ptr so st N B logTarget).toAlgKernel.body.drop 5 with
  | (.forRangeInt _ _ _ _ body) :: _ => body
  | _ => []

private theorem kldiv_triton_bwd_loop_lockstep
    (input_ptr target_ptr : RegionName) (so st N B pid : Nat) (logTarget : Bool) (hB : 0 < B) :
    ∀ (rem cur : Nat) (_ : rem = N - cur) (s₁ s₂ : BlockState),
      s₁.AgreeOn (fun r o => kldivTritonBwdRead target_ptr st N pid (r, o) ∨
        (r = input_ptr ∧ ∃ col, col < min cur N ∧ o = pid * so + col)) s₂ →
      s₁.regs .ptr [] "target_ptr" = some (Tile.scalar (target_ptr, pid * st)) →
      s₁.regs .ptr [] "input_ptr" = some (Tile.scalar (input_ptr, pid * so)) →
      ∃ F₁ F₂,
        stepForRangeIntAux "i" (cur : Int) (N : Int) B
          (kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget) s₁ = some F₁ ∧
        stepForRangeIntAux "i" (cur : Int) (N : Int) B
          (kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget) s₂ = some F₂ ∧
        BlockState.WriteWithin (kldivTritonBwdOwn input_ptr so N pid) s₁ F₁ ∧
        BlockState.WriteWithin (kldivTritonBwdOwn input_ptr so N pid) s₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivTritonBwdOwn input_ptr so N pid (r, o)) F₂ := by
  intro rem
  induction rem using Nat.strong_induction_on with
  | h rem ih =>
    intro cur hrem s₁ s₂ hAg hT hI
    have hBne : B ≠ 0 := Nat.ne_of_gt hB
    by_cases hlt : cur < N
    · have hltI : (cur : Int) < (N : Int) := Int.ofNat_lt.mpr hlt
      rw [stepForRangeIntAux_lt hBne hltI, stepForRangeIntAux_lt hBne hltI]
      let u0₁ := s₁.setReg "i" .int [] (Tile.scalar (cur : Int))
      let u0₂ := s₂.setReg "i" .int [] (Tile.scalar (cur : Int))
      let offV : Tile .int [B] := ⟨fun i => (cur : Int) + (i.1.val : Int)⟩
      let maskV : Tile .bool [B] := ⟨fun i => decide (cur + i.1.val < N)⟩
      let u2₁ := (u0₁.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV
      let u2₂ := (u0₂.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV
      have hAg2 := ((hAg.setReg "i" .int [] (Tile.scalar (cur : Int))).setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV
      have hOffNat : ∀ i : TileIndex [B], (offV.data i).toNat = cur + i.1.val := fun i => by
        show ((cur : Int) + (i.1.val : Int)).toNat = cur + i.1.val; omega
      let tPtrV : Tile .ptr [B] := ⟨fun i => (target_ptr, pid * st + (cur + i.1.val))⟩
      let iPtrV : Tile .ptr [B] := ⟨fun i => (input_ptr, pid * so + (cur + i.1.val))⟩
      have hT21 : u2₁.regs .ptr [] "target_ptr" = some (Tile.scalar (target_ptr, pid * st)) := by simp [u2₁, u0₁, BlockState.setReg, hT]
      have hO21 : u2₁.regs .int [B] "offsets" = some offV := by simp [u2₁, BlockState.setReg]
      have hTP1 := evalOp_ptrAdd_castIntToNat u2₁ "target_ptr" "offsets" target_ptr (pid * st) offV _ hT21 hO21 hOffNat
      have hTP2 := evalOp_ptrAdd_castIntToNat u2₂ "target_ptr" "offsets" target_ptr (pid * st) offV _
        (by rw [← hAg2.regs]; exact hT21) (by rw [← hAg2.regs]; exact hO21) hOffNat
      obtain ⟨vt, hvt1, hvt2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [B])
        (m := .ref .bool [B] "mask") (pad := .zero) (pv := tPtrV) (mv := maskV) (ov := ⟨fun _ => some 0.0⟩)
        (oth := .broadcast (.const 0.0) [B])
        hTP1 hTP2 (by simp [u2₁, BlockState.setReg]) (by rw [evalOp_ref, ← hAg2.regs]; simp [BlockState.setReg])
        (by simp) (by simp)
        (fun i ha => hAg2.mem (Or.inl ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩))
      let u3₁ := u2₁.setReg "target" .real [B] vt
      let u3₂ := u2₂.setReg "target" .real [B] vt
      have hAg3 : u3₁.AgreeOn _ u3₂ := hAg2.setReg "target" .real [B] vt
      have hResBlock : ∃ vRes : Tile .real [B],
          stepStmt ((kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget).drop 3).head! u3₁ =
            some (u3₁.setReg "res" .real [B] vRes) ∧
          stepStmt ((kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget).drop 3).head! u3₂ =
            some (u3₂.setReg "res" .real [B] vRes) := by
        have hT3 : ∃ v, evalOp (.ref .real [B] "target") u3₁ = some v := ⟨vt, by simp [u3₁, BlockState.setReg]⟩
        cases logTarget
        · obtain ⟨v1, h1a, h1b, _⟩ := stepStmt_assign_opaque_agree "res"
            (.mul NumericDType.real .scalarR (.ref .real [B] "target") (.const (-1 : ℝ)))
            hAg3 (evalOp_ex_mul hT3 evalOp_ex_const)
          refine ⟨v1, ?_, ?_⟩
          · change stepStmt (.ifThenElse (.boolNot (.constBool false)) _ _) u3₁ = _
            rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp]; rfl), if_pos rfl,
                stepStmts.cons_some (by exact h1a), stepStmts.nil]
          · change stepStmt (.ifThenElse (.boolNot (.constBool false)) _ _) u3₂ = _
            rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp]; rfl), if_pos rfl,
                stepStmts.cons_some (by exact h1b), stepStmts.nil]
        · obtain ⟨v1, h1a, h1b, _⟩ := stepStmt_assign_opaque_agree (d := .real) "res"
            (.negFloat .real (.exp (.ref .real [B] "target")))
            hAg3 (evalOp_ex_negFloat (d := .real) (evalOp_ex_exp hT3))
            (by unfold Op.SafeAt; simp [Op.SafeAt])
          refine ⟨v1, ?_, ?_⟩
          · change stepStmt (.ifThenElse (.boolNot (.constBool true)) _ _) u3₁ = _
            rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp]; rfl), if_neg Bool.false_ne_true,
                stepStmts.cons_some (by exact h1a), stepStmts.nil]
          · change stepStmt (.ifThenElse (.boolNot (.constBool true)) _ _) u3₂ = _
            rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp]; rfl), if_neg Bool.false_ne_true,
                stepStmts.cons_some (by exact h1b), stepStmts.nil]
      obtain ⟨vRes, hR1, hR2⟩ := hResBlock
      let u4₁ := u3₁.setReg "res" .real [B] vRes
      let u4₂ := u3₂.setReg "res" .real [B] vRes
      have hAg4 := hAg3.setReg "res" .real [B] vRes
      have hI41 : u4₁.regs .ptr [] "input_ptr" = some (Tile.scalar (input_ptr, pid * so)) := by simp [u4₁, u3₁, u2₁, u0₁, BlockState.setReg, hI]
      have hO41 : u4₁.regs .int [B] "offsets" = some offV := by simp [u4₁, u3₁, u2₁, BlockState.setReg]
      have hIP1 := evalOp_ptrAdd_castIntToNat u4₁ "input_ptr" "offsets" input_ptr (pid * so) offV _ hI41 hO41 hOffNat
      have hIP2 := evalOp_ptrAdd_castIntToNat u4₂ "input_ptr" "offsets" input_ptr (pid * so) offV _
        (by rw [← hAg4.regs]; exact hI41) (by rw [← hAg4.regs]; exact hO41) hOffNat
      have hSt := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [B])
        (val := .ref .real [B] "res") (m := .ref .bool [B] "mask")
        (pv := iPtrV) (vv := vRes) (mv := maskV)
        (own := kldivTritonBwdOwn input_ptr so N pid) hAg4
        (by simp [BlockState.setReg]) (by rw [evalOp_ref, ← hAg4.regs]; simp [BlockState.setReg])
        (by simp [u3₁, u2₁, BlockState.setReg])
        (by rw [evalOp_ref, ← hAg4.regs]; simp [u3₁, u2₁, BlockState.setReg])
        hIP1 hIP2 (fun i ha => ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)
      obtain ⟨u5₁, u5₂, hS1, hS2, hW1, hW2, hRegs5, hAg5⟩ := hSt
      have hBody : ∀ (u0 u5 : BlockState),
          u0.regs .int [] "i" = some (Tile.scalar (cur : Int)) →
          evalOp (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "target_ptr") (.castIntToNat (.ref .int [B] "offsets"))))
            (.maskOther (.ref .bool [B] "mask") (.broadcast (.const 0.0) [B])))
            ((u0.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV) = some vt →
          stepStmt ((kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget).drop 3).head!
            (((u0.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV).setReg "target" .real [B] vt) =
            some ((((u0.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV).setReg "target" .real [B] vt).setReg "res" .real [B] vRes) →
          stepStmt (.store .real [B] (.ptr (.ptrAdd .scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [B] "offsets"))))
            (.ref .real [B] "res") (.mask (.ref .bool [B] "mask")))
            ((((u0.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV).setReg "target" .real [B] vt).setReg "res" .real [B] vRes) = some u5 →
          stepStmts (kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget) u0 = some u5 := by
        intro u0 u5 hi hld hres hst
        have hSplit : kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget =
            (.assign .int [B] "offsets" (.add NumericDType.int .scalarL (.ref .int [] "i") (.castNatToInt (.arange B)))) ::
            (.assign .bool [B] "mask" (.lt ComparableDType.int .scalarR (.ref .int [B] "offsets") (.constInt (N : Int)))) ::
            (.assign .real [B] "target" (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "target_ptr") (.castIntToNat (.ref .int [B] "offsets"))))
              (.maskOther (.ref .bool [B] "mask") (.broadcast (.const 0.0) [B])))) ::
            ((kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget).drop 3).head! ::
            [ .store .real [B] (.ptr (.ptrAdd .scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [B] "offsets"))))
                (.ref .real [B] "res") (.mask (.ref .bool [B] "mask")) ] := by
          cases logTarget <;> rfl
        rw [hSplit]
        have hS1' : stepStmt (.assign .int [B] "offsets" (.add NumericDType.int .scalarL (.ref .int [] "i") (.castNatToInt (.arange B)))) u0 =
            some (u0.setReg "offsets" .int [B] offV) := by
          simp only [stepStmt, evalOp, hi, Bind.bind, Option.bind, Option.some.injEq]; congr 1
        have hS2' : stepStmt (.assign .bool [B] "mask" (.lt ComparableDType.int .scalarR (.ref .int [B] "offsets") (.constInt (N : Int))))
            (u0.setReg "offsets" .int [B] offV) =
            some ((u0.setReg "offsets" .int [B] offV).setReg "mask" .bool [B] maskV) := by
          simp only [stepStmt, evalOp, BlockState.setReg_same, Bind.bind, Option.bind, Option.some.injEq]
          congr 1; apply tile_ext; intro i
          simp only [maskV, offV, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            ComparableDType.lt, decide_eq_decide]
          change ((cur : Int) + (i.1.val : Int) < (N : Int)) ↔ (cur + i.1.val < N); omega
        rw [stepStmts.cons_some hS1', stepStmts.cons_some hS2',
            stepStmts.cons_some (by simp only [stepStmt, hld]; rfl),
            stepStmts.cons_some hres, stepStmts.cons_some hst, stepStmts.nil]
      rw [hBody u0₁ u5₁ (by simp [u0₁, BlockState.setReg]) hvt1 hR1 hS1,
          hBody u0₂ u5₂ (by simp [u0₂, BlockState.setReg]) hvt2 hR2 hS2]
      have hNextCast : (cur : Int) + (B : Int) = ((cur + B : Nat) : Int) := by omega
      rw [hNextCast]
      have hAg5' : u5₁.AgreeOn (fun r o => kldivTritonBwdRead target_ptr st N pid (r, o) ∨
          (r = input_ptr ∧ ∃ col, col < min (cur + B) N ∧ o = pid * so + col)) u5₂ := by
        refine agreeOn_mono hAg5 fun r o h => ?_
        rcases h with hR | ⟨hr, col, hcol, ho⟩
        · exact Or.inl (Or.inl hR)
        · by_cases hltC : col < cur
          · exact Or.inl (Or.inr ⟨hr, col, by omega, ho⟩)
          · refine Or.inr ⟨(⟨col - cur, by omega⟩, PUnit.unit), ?_, ?_⟩
            · simp only [maskV, decide_eq_true_eq]; omega
            · simp only [iPtrV, Prod.mk.injEq]; exact ⟨hr.symm, by omega⟩
      obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hAgF⟩ :=
        ih (N - (cur + B)) (by omega) (cur + B) rfl u5₁ u5₂ hAg5'
          (by rw [hRegs5]; simp [u3₁, u2₁, u0₁, BlockState.setReg, hT])
          (by rw [hRegs5]; simp [u3₁, u2₁, u0₁, BlockState.setReg, hI])
      exact ⟨F₁, F₂, hF1, hF2,
        fun r o hnot => (hW1 r o hnot).trans (hWF1 r o hnot),
        fun r o hnot => (hW2 r o hnot).trans (hWF2 r o hnot), hAgF⟩
    · have hgeI : (N : Int) ≤ (cur : Int) := Int.ofNat_le.mpr (Nat.le_of_not_lt hlt)
      rw [stepForRangeIntAux_ge hBne hgeI, stepForRangeIntAux_ge hBne hgeI]
      refine ⟨s₁, s₂, rfl, rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
        agreeOn_mono hAg fun r o h => ?_⟩
      rcases h with ⟨hr, col, hcol, ho⟩
      exact Or.inr ⟨hr, col, by omega, ho⟩

/-- Row 3 (`kldiv_triton` backward): every written cell lies in `input_ptr` within `[0, n_rows * so)`. -/
theorem kldiv_triton_backward_foot_inBounds
    (input_ptr : RegionName) (so N rows n_rows : Nat)
    (hRows : rows ≤ n_rows) (hStride : N ≤ so)
    (idx : GridIndex ⟨[rows]⟩) (r : RegionName) (o : Nat)
    (ha : kldivTritonBwdOwn input_ptr so N (idx.toPids 0) (r, o)) :
    o < regionAlloc input_ptr (n_rows * so) r := by
  have hpLt : idx.toPids 0 < n_rows := lt_of_lt_of_le (grid1_pid0_lt idx) hRows
  have hpS : (idx.toPids 0 + 1) * so ≤ n_rows * so := Nat.mul_le_mul_right so hpLt
  rw [Nat.add_mul, Nat.one_mul] at hpS
  rcases ha with ⟨rfl, col, hcol, rfl⟩
  simp only [regionAlloc, ↓reduceIte]; omega

/-- Whole-grid structural theorem for `kldiv_triton` backward (`KldivTriton.backwardTemplateKernel`,
all `logTarget : Bool`) over any 1D grid `⟨[rows]⟩`. -/
theorem kldiv_triton_backward_structural
    (input_ptr target_ptr : RegionName) (so st N B rows n_rows : Nat) (logTarget : Bool)
    (hB : 0 < B) (hRows : rows ≤ n_rows) (hStride : N ≤ so) (s : BlockState) :
    GridStructural
      (backwardTemplateKernel input_ptr target_ptr so st N B logTarget).toAlgKernel
      ⟨[rows]⟩
      (fun idx => kldivTritonBwdOwn input_ptr so N (idx.toPids 0))
      (fun idx => kldivTritonBwdRead target_ptr st N (idx.toPids 0))
      (regionAlloc input_ptr (n_rows * so))
      s := by
  let k := (backwardTemplateKernel input_ptr target_ptr so st N B logTarget).toAlgKernel
  have hLock : ∀ (st₁ st₂ : BlockState),
      st₁.AgreeOn (fun r o => kldivTritonBwdRead target_ptr st N (st₁.pids 0) (r, o)) st₂ →
      ∃ F₁ F₂,
        exec k st₁ = some F₁ ∧ exec k st₂ = some F₂ ∧
        BlockState.WriteWithin (kldivTritonBwdOwn input_ptr so N (st₁.pids 0)) st₁ F₁ ∧
        BlockState.WriteWithin (kldivTritonBwdOwn input_ptr so N (st₁.pids 0)) st₂ F₂ ∧
        F₁.AgreeOn (fun r o => kldivTritonBwdOwn input_ptr so N (st₁.pids 0) (r, o)) F₂ := by
    intro st₁ st₂ hAg
    let pid := st₁.pids 0
    have hPre : ∀ (bs : BlockState), bs.pids 0 = pid →
        ∃ s5, stepStmts (k.body.take 5) bs = some s5 ∧ s5.mem = bs.mem ∧
          s5.regs .ptr [] "target_ptr" = some (Tile.scalar (target_ptr, pid * st)) ∧
          s5.regs .ptr [] "input_ptr" = some (Tile.scalar (input_ptr, pid * so)) := by
      intro bs hp
      cases logTarget <;> (
        dsimp only [k, backwardTemplateKernel, backwardSignature,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.take]
        iterate 5 rw [stepStmts.cons_some (by simp [stepStmt, evalOp]; rfl)]
        simp only [stepStmts.nil]
        refine ⟨_, rfl, rfl, ?_, ?_⟩
        · simp only [BlockState.setReg,
            show ("target_ptr" : RegName) ≠ "mask" by decide,
            show ("target_ptr" : RegName) ≠ "offsets" by decide, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i; cases i
          simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            NumericDType.mul, Nat.zero_add, Prod.mk.injEq, true_and]
          rw [← Int.natCast_mul, Int.toNat_natCast]
        · simp only [BlockState.setReg,
            show ("input_ptr" : RegName) ≠ "mask" by decide,
            show ("input_ptr" : RegName) ≠ "offsets" by decide,
            show ("input_ptr" : RegName) ≠ "target_ptr" by decide, ↓reduceDIte, castTile, Option.some.injEq]
          apply tile_ext; intro i; cases i
          simp only [hp, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data,
            NumericDType.mul, Nat.zero_add, Prod.mk.injEq, true_and]
          rw [← Int.natCast_mul, Int.toNat_natCast])
    obtain ⟨s5₁, hP1, hm1, hT1, hI1⟩ := hPre st₁ rfl
    obtain ⟨s5₂, hP2, hm2, _, _⟩ := hPre st₂ (by rw [← hAg.pids])
    have hPreSafe : Stmt.TraceSafeList (fun _ => 0) (k.body.take 5) st₁ := by
      cases logTarget <;> simp [k, backwardTemplateKernel, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind,
        List.take, Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt, stepStmt, evalOp]
    have hPreMem2 : ∀ u₂, stepStmts (k.body.take 5) st₂ = some u₂ → u₂.mem = st₂.mem := fun u₂ hu => by
      rw [hP2] at hu; cases hu; exact hm2
    obtain ⟨s5₂', hP2', hAg5, _⟩ := stepStmts_pure_agree (k.body.take 5) hAg hP1 hPreSafe hm1 hPreMem2
    have hs5Eq : s5₂' = s5₂ := Option.some.inj (hP2'.symm.trans hP2)
    rw [hs5Eq] at hAg5
    have hAg5' : s5₁.AgreeOn (fun r o => kldivTritonBwdRead target_ptr st N pid (r, o) ∨
        (r = input_ptr ∧ ∃ col, col < min 0 N ∧ o = pid * so + col)) s5₂ := by
      refine agreeOn_mono hAg5 fun r o h => ?_
      rcases h with hR | ⟨_, col, hcol, _⟩
      · exact hR
      · omega
    obtain ⟨F₁, F₂, hL1F, hL2F, hW1, hW2, hAgF⟩ :=
      kldiv_triton_bwd_loop_lockstep input_ptr target_ptr so st N B pid logTarget hB
        N 0 (by omega) s5₁ s5₂ hAg5' hT1 hI1
    have hStitch : ∀ (bs s5 F : BlockState),
        stepStmts (k.body.take 5) bs = some s5 →
        stepForRangeIntAux "i" 0 (N : Int) B
          (kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget) s5 = some F →
        exec k bs = some F := by
      intro bs s5 F hP hL
      have hSplit : k.body = k.body.take 5 ++ k.body.drop 5 := (List.take_append_drop 5 k.body).symm
      change stepStmts k.body bs = some F
      rw [hSplit, stepStmts.append_some hP]
      have hD5 : k.body.drop 5 =
          [ .forRangeInt "i" (.constInt 0) (.constInt (N : Int)) (.constNat B)
              (kldivTritonBwdLoopBody input_ptr target_ptr so st N B logTarget) ] := by
        cases logTarget <;> rfl
      rw [hD5, stepStmts.cons_some (by
        rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := N) (stepV := B) (by simp) (by simp) (by simp)]
        exact hL), stepStmts.nil]
    exact ⟨F₁, F₂, hStitch st₁ s5₁ F₁ hP1 hL1F, hStitch st₂ s5₂ F₂ hP2 hL2F,
      fun r o hnot => (congrFun (congrFun hm1 r) o).symm.trans (hW1 r o hnot),
      fun r o hnot => (congrFun (congrFun hm2 r) o).symm.trans (hW2 r o hnot), hAgF⟩
  have hProg : ∀ (bs : BlockState) (idx : GridIndex ⟨[rows]⟩),
      ProgramStructural k
        (kldivTritonBwdOwn input_ptr so N (idx.toPids 0))
        (kldivTritonBwdRead target_ptr st N (idx.toPids 0))
        (bs.withGridIndex idx) := by
    intro bs idx
    exact ProgramStructural.ofLockstep fun st₁ st₂ hAg hp _ _ _ => by
      have hp0 : st₁.pids 0 = idx.toPids 0 := congrFun hp 0
      rw [← hp0] at hAg ⊢
      exact hLock st₁ st₂ hAg
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun bs idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (kldiv_triton_backward_foot_inBounds input_ptr so N rows n_rows hRows hStride)
  · have hP := hProg bs idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, c1, hc1, ho1⟩; rcases h₂ with ⟨_, c2, hc2, ho2⟩
    exact hne (grid1_ext (strided_row_inj hc1 hc2 hStride (ho1.symm.trans ho2)).1)

end KldivTritonRow

/-! ## Section 9: `spinning_lock_reduction` (Row 9 — Named Refusal)

`bench/tritonbench_g/spinning_lock_reduction/Kernels.lean` does **not** elaborate to a
`ComputeKernel` and does **not** project via `ComputeKernel.toAlgorithm?` or execute under
`GridLaunchedOrdinary`. Its quoted source (`SpinningLock.reductionSource` and
`SpinningLock.areaSource`) uses `PastedControlSource.Invocation` decoded by
`SpinningLock.SourceAdapter.decode` into task-local `SourceReader.Statement` bodies
containing nested `while` loops, spin-wait `tl.atomic_cas(locks + next_pid, ...)`,
`tl.debug_barrier()`, and `tl.atomic_xchg(locks + pid, lock_ready)` for cross-CTA
synchronization across nine rounds.

Accordingly, **no `GridStructural`, no exterior write-frame preservation, and no read-locality
theorem is claimed for `spinning_lock_reduction`**. We record an exact named refusal theorem
witnessing the non-ordinary control/synchronization statements in both decoded bodies, plus
a standalone pure index-arithmetic disjointness lemma on the partial-tile address formula
`Wide.pAddress` (clearly not a `GridStructural` or operational launch guarantee). -/

section SpinningLockRefusalRow
open VeriTile.Bench.Repairs.SpinningLock

mutual
/-- Structural detector for constructs outside `ComputeKernel.toAlgorithm?` / `GridLaunchedOrdinary`:
`while` loops with atomic CAS spin-waits, atomic `xchg` lock releases, and block barriers. -/
def spinningLockHasSpinOrSync : SourceReader.Statement → Bool
  | .whileLoop (.casNe _ _ _ _) _ => true
  | .xchg _ _ => true
  | .blockBarrier => true
  | .forRange _ _ _ body => spinningLockListHasSpinOrSync body
  | .branch _ yes no => spinningLockListHasSpinOrSync yes || spinningLockListHasSpinOrSync no
  | .whileLoop _ body => spinningLockListHasSpinOrSync body
  | _ => false

def spinningLockListHasSpinOrSync : List SourceReader.Statement → Bool
  | [] => false
  | st :: rest => spinningLockHasSpinOrSync st || spinningLockListHasSpinOrSync rest
end

/-- Named refusal theorem for `spinning_lock_reduction`: both quoted sources (`reductionSource`
and `areaSource`) decode via `SourceAdapter.decode` (outside `ComputeKernel` / `toAlgorithm?` /
`GridLaunchedOrdinary`) to `SourceReader.Statement` bodies that contain spin-wait
`while (tl.atomic_cas ...)` / `tl.debug_barrier()` / `tl.atomic_xchg`. No `GridStructural`,
frame, or read-locality claim is made for this row. -/
theorem spinning_lock_reduction_refusal_outside_compute_kernel :
    SourceAdapter.decode reductionSource = .ok kernel ∧
    SourceAdapter.decode areaSource = .ok areaKernel ∧
    spinningLockListHasSpinOrSync kernel = true ∧
    spinningLockListHasSpinOrSync areaKernel = true :=
  ⟨kernelDecoded.property, areaKernelDecoded.property, rfl, rfl⟩

/-- Pure index-arithmetic disjointness for the partial-buffer tile address `Wide.pAddress h q lane`
across distinct producers `q₁ ≠ q₂` (pure integer arithmetic only; NOT an operational
`GridStructural` or `GridLaunchedOrdinary` theorem). -/
theorem spinning_lock_reduction_partial_addr_disjoint
    (h : VeriTile.Bench.TritonBenchG.SpinningLock.HostArgs)
    {q₁ q₂ lane₁ lane₂ : Nat} (hq : q₁ ≠ q₂)
    (hl₁ : lane₁ < h.bm * h.bn) (hl₂ : lane₂ < h.bm * h.bn) :
    Wide.pAddress h q₁ lane₁ ≠ Wide.pAddress h q₂ lane₂ := by
  intro heq
  simp only [Wide.pAddress, Nat.cast_inj] at heq
  rw [Nat.mul_assoc q₁ h.bm h.bn, Nat.mul_assoc q₂ h.bm h.bn] at heq
  exact hq (block_offset_inj hl₁ hl₂ heq).1

end SpinningLockRefusalRow

/-! ## Section 10 & 11: `token_softmax_bloom` (Row 10) and `token_softmax_llama` (Row 11)

Both kernels read batch sequence length `B_Seqlen` and batch start offset `B_Start_Loc`
(indirect metadata) and perform a single-block 1D softmax over `Logics` writing `Prob_Out`
at metadata-indexed offsets. `TokenSoftmaxBloom.indexCommutedSource` differs from
`TokenSoftmaxLlama.Strided.sourceKernel` only by commuting `stride_length * cur_batch`.
Because the write footprint depends on read-only batch metadata (`B_Seqlen`, `B_Start_Loc`),
both rows are certified with `GridStructuralIndirect` across ALL `dtype : FloatDType` profiles,
exposing tight per-program `readDom` (`B_Seqlen`, `B_Start_Loc`, and only the active `Logics`
tokens of `(cur_batch, cur_head)`). -/

section TokenSoftmaxRows
open VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided
open VeriTile.Bench.Repairs.TokenSoftmaxBloom

/-- Read an integer metadata cell from raw memory (matches `BlockState.readMemValue .int` by `rfl`). -/
def readIntCell (m : RegionName → Nat → MemCell) (r : RegionName) (o : Nat) : Int :=
  match (m r o).readAs .int with
  | some v => v
  | none => 0

private theorem readMemValue_int_eq (s : BlockState) (r : RegionName) (o : Nat) :
    s.readMemValue .int r o = readIntCell s.mem r o := rfl

/-- Exact `toAlgorithm?` projection for `token_softmax_llama` across all `FloatDType` profiles. -/
theorem token_softmax_llama_toAlgorithm_ok (dtype : FloatDType)
    (Logics : RegionName) (B_Start_Loc B_Seqlen : Region .int) (Prob_Out : RegionName)
    (stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE : Nat) :
    (sourceKernel dtype Logics B_Start_Loc B_Seqlen Prob_Out
      stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgorithm? =
      .ok (sourceKernel dtype Logics B_Start_Loc B_Seqlen Prob_Out
        stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgKernel := by
  cases dtype <;> rfl

/-- Exact `toAlgorithm?` projection for `token_softmax_bloom` across all `FloatDType` profiles. -/
theorem token_softmax_bloom_toAlgorithm_ok (dtype : FloatDType)
    (Logics : RegionName) (B_Start_Loc B_Seqlen : Region .int) (Prob_Out : RegionName)
    (stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE : Nat) :
    (indexCommutedSource dtype Logics B_Start_Loc B_Seqlen Prob_Out
      stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgorithm? =
      .ok (indexCommutedSource dtype Logics B_Start_Loc B_Seqlen Prob_Out
        stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgKernel := by
  cases dtype <;> rfl

def tokenSoftmaxOwn (Prob_Out : RegionName) (B_Start_Loc B_Seqlen : Region .int)
    (stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE : Nat)
    (m : RegionName → Nat → MemCell) (b h : Nat) : WriteFootprint :=
  fun cell =>
    cell.1 = Prob_Out ∧ ∃ c, c < BLOCK_SIZE ∧
      (c : Int) < readIntCell m (Region.cast B_Seqlen) (b * stride_length) ∧
      cell.2 = ((h : Int) * (stride_prob_h : Int) +
        (readIntCell m (Region.cast B_Start_Loc) (b * stride_start) + (c : Int)) * (stride_prob_bs : Int)).toNat

def tokenSoftmaxRead (Logics : RegionName) (B_Start_Loc B_Seqlen : Region .int)
    (stride_start stride_length stride_logic_h stride_logic_bs BLOCK_SIZE : Nat)
    (m : RegionName → Nat → MemCell) (b h : Nat) : WriteFootprint :=
  fun cell =>
    (cell = (Region.cast B_Seqlen, b * stride_length) ∨
      cell = (Region.cast B_Start_Loc, b * stride_start)) ∨
    (cell.1 = Logics ∧ ∃ c, c < BLOCK_SIZE ∧
      (c : Int) < readIntCell m (Region.cast B_Seqlen) (b * stride_length) ∧
      cell.2 = ((h : Int) * (stride_logic_h : Int) +
        (readIntCell m (Region.cast B_Start_Loc) (b * stride_start) + (c : Int)) * (stride_logic_bs : Int)).toNat)

private theorem token_softmax_body_lockstep (commuted : Bool) (dtype : FloatDType)
    (Logics : RegionName) (B_Start_Loc B_Seqlen : Region .int) (Prob_Out : RegionName)
    (stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE : Nat)
    (hB : 0 < BLOCK_SIZE) (st₁ st₂ : BlockState)
    (hAg : st₁.AgreeOn (fun r o =>
      tokenSoftmaxRead Logics B_Start_Loc B_Seqlen stride_start stride_length stride_logic_h stride_logic_bs BLOCK_SIZE
        st₁.mem (st₁.pids 0) (st₁.pids 1) (r, o)) st₂) :
    let k := (if commuted then
      indexCommutedSource dtype Logics B_Start_Loc B_Seqlen Prob_Out
        stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE
      else
      sourceKernel dtype Logics B_Start_Loc B_Seqlen Prob_Out
        stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgKernel
    ∃ F₁ F₂,
      exec k st₁ = some F₁ ∧ exec k st₂ = some F₂ ∧
      BlockState.WriteWithin (tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE st₁.mem (st₁.pids 0) (st₁.pids 1)) st₁ F₁ ∧
      BlockState.WriteWithin (tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE st₁.mem (st₁.pids 0) (st₁.pids 1)) st₂ F₂ ∧
      F₁.AgreeOn (fun r o => tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE st₁.mem (st₁.pids 0) (st₁.pids 1) (r, o)) F₂ := by
  intro k
  let b := st₁.pids 0
  let h := st₁.pids 1
  let seqLen := readIntCell st₁.mem (Region.cast B_Seqlen) (b * stride_length)
  let startLoc := readIntCell st₁.mem (Region.cast B_Start_Loc) (b * stride_start)
  let colV : Tile .int [BLOCK_SIZE] := ⟨fun i => (i.1.val : Int)⟩
  let u3₁ := ((st₁.setReg "cur_batch" .int [] (Tile.scalar (b : Int))).setReg "cur_head" .int [] (Tile.scalar (h : Int))).setReg "col_offsets" .int [BLOCK_SIZE] colV
  let u3₂ := ((st₂.setReg "cur_batch" .int [] (Tile.scalar (b : Int))).setReg "cur_head" .int [] (Tile.scalar (h : Int))).setReg "col_offsets" .int [BLOCK_SIZE] colV
  have hAg3 : u3₁.AgreeOn _ u3₂ :=
    ((hAg.setReg "cur_batch" .int [] (Tile.scalar (b : Int))).setReg "cur_head" .int [] (Tile.scalar (h : Int))).setReg "col_offsets" .int [BLOCK_SIZE] colV
  have hSeqMem : st₁.mem (Region.cast B_Seqlen) (b * stride_length) = st₂.mem (Region.cast B_Seqlen) (b * stride_length) :=
    hAg.mem (Or.inl (Or.inl rfl))
  have hStartMem : st₁.mem (Region.cast B_Start_Loc) (b * stride_start) = st₂.mem (Region.cast B_Start_Loc) (b * stride_start) :=
    hAg.mem (Or.inl (Or.inr rfl))
  have hSeqEq : readIntCell st₂.mem (Region.cast B_Seqlen) (b * stride_length) = seqLen := by
    simp only [seqLen, readIntCell, hSeqMem]
  have hStartEq : readIntCell st₂.mem (Region.cast B_Start_Loc) (b * stride_start) = startLoc := by
    simp only [startLoc, readIntCell, hStartMem]
  let u4₁ := u3₁.setReg "cur_batch_seq_len" .int [] (Tile.scalar seqLen)
  let u4₂ := u3₂.setReg "cur_batch_seq_len" .int [] (Tile.scalar seqLen)
  let u5₁ := u4₁.setReg "cur_batch_in_all_start_index" .int [] (Tile.scalar startLoc)
  let u5₂ := u4₂.setReg "cur_batch_in_all_start_index" .int [] (Tile.scalar startLoc)
  have hAg5 : u5₁.AgreeOn _ u5₂ :=
    (hAg3.setReg "cur_batch_seq_len" .int [] (Tile.scalar seqLen)).setReg "cur_batch_in_all_start_index" .int [] (Tile.scalar startLoc)
  -- Prefix (first 5 statements: cur_batch, cur_head, col_offsets, cur_batch_seq_len, cur_batch_in_all_start_index)
  have hPre : ∀ (bs : BlockState), bs.pids 0 = b → bs.pids 1 = h →
      readIntCell bs.mem (Region.cast B_Seqlen) (b * stride_length) = seqLen →
      readIntCell bs.mem (Region.cast B_Start_Loc) (b * stride_start) = startLoc →
      stepStmts (k.body.take 5) bs =
        some (((((bs.setReg "cur_batch" .int [] (Tile.scalar (b : Int))).setReg "cur_head" .int [] (Tile.scalar (h : Int))).setReg "col_offsets" .int [BLOCK_SIZE] colV).setReg "cur_batch_seq_len" .int [] (Tile.scalar seqLen)).setReg "cur_batch_in_all_start_index" .int [] (Tile.scalar startLoc)) := by
    intro bs hpb hph hsq hst
    have hPreEq : k.body.take 5 =
        [ .assign .int [] "cur_batch" (.castNatToInt (.programId 0)),
          .assign .int [] "cur_head" (.castNatToInt (.programId 1)),
          .assign .int [BLOCK_SIZE] "col_offsets" (.castNatToInt (.arange BLOCK_SIZE)),
          .assign .int [] "cur_batch_seq_len"
            (.load .int (.region B_Seqlen (.castIntToNat (if commuted then
              .mul NumericDType.int Broadcast.nil (.castNatToInt (.constNat stride_length)) (.ref .int [] "cur_batch")
            else
              .mul NumericDType.int Broadcast.nil (.ref .int [] "cur_batch") (.castNatToInt (.constNat stride_length))))) .none),
          .assign .int [] "cur_batch_in_all_start_index"
            (.load .int (.region B_Start_Loc (.castIntToNat
              (.mul NumericDType.int Broadcast.nil (.ref .int [] "cur_batch") (.castNatToInt (.constNat stride_start))))) .none) ] := by
      cases commuted <;> cases dtype <;> rfl
    rw [hPreEq]
    rw [stepStmts.cons_some (s' := bs.setReg "cur_batch" .int [] (Tile.scalar (b : Int))) (by simp [stepStmt, evalOp, hpb])]
    rw [stepStmts.cons_some (s' := (bs.setReg "cur_batch" .int [] (Tile.scalar (b : Int))).setReg "cur_head" .int [] (Tile.scalar (h : Int))) (by simp [stepStmt, evalOp, hph])]
    rw [stepStmts.cons_some (s' := ((bs.setReg "cur_batch" .int [] (Tile.scalar (b : Int))).setReg "cur_head" .int [] (Tile.scalar (h : Int))).setReg "col_offsets" .int [BLOCK_SIZE] colV) (by simp [stepStmt, evalOp, colV])]
    rw [stepStmts.cons_some (s' := (((bs.setReg "cur_batch" .int [] (Tile.scalar (b : Int))).setReg "cur_head" .int [] (Tile.scalar (h : Int))).setReg "col_offsets" .int [BLOCK_SIZE] colV).setReg "cur_batch_seq_len" .int [] (Tile.scalar seqLen)) (by
      unfold stepStmt
      rw [evalOp_load_region_none_eq (ov := Tile.scalar (b * stride_length)) (by
        cases commuted <;> (
          simp only [Bool.false_eq_true, ↓reduceIte, evalOp, BlockState.setReg,
            show ("cur_batch" : RegName) ≠ "col_offsets" by decide,
            show ("cur_batch" : RegName) ≠ "cur_head" by decide, ↓reduceDIte, castTile,
            Bind.bind, Option.bind, Option.some.injEq]
          apply tile_ext; intro i; cases i
          simp only [Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data, NumericDType.mul, Int.ofNat_eq_natCast]
          rw [← Int.natCast_mul, Int.toNat_natCast]
          try exact Nat.mul_comm _ _))]
      simp only [Bind.bind, Option.bind, Option.some.injEq]
      congr 1; apply tile_ext; intro i; cases i; exact hsq)]
    rw [stepStmts.cons_some (s' := ((((bs.setReg "cur_batch" .int [] (Tile.scalar (b : Int))).setReg "cur_head" .int [] (Tile.scalar (h : Int))).setReg "col_offsets" .int [BLOCK_SIZE] colV).setReg "cur_batch_seq_len" .int [] (Tile.scalar seqLen)).setReg "cur_batch_in_all_start_index" .int [] (Tile.scalar startLoc)) (by
      unfold stepStmt
      rw [evalOp_load_region_none_eq (ov := Tile.scalar (b * stride_start)) (by
        simp only [evalOp, BlockState.setReg,
          show ("cur_batch" : RegName) ≠ "cur_batch_seq_len" by decide,
          show ("cur_batch" : RegName) ≠ "col_offsets" by decide,
          show ("cur_batch" : RegName) ≠ "cur_head" by decide, ↓reduceDIte, castTile,
          Bind.bind, Option.bind, Option.some.injEq]
        apply tile_ext; intro i; cases i
        simp only [Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data, NumericDType.mul, Int.ofNat_eq_natCast]
        rw [← Int.natCast_mul, Int.toNat_natCast])]
      simp only [Bind.bind, Option.bind, Option.some.injEq]
      congr 1; apply tile_ext; intro i; cases i; exact hst)]
    exact stepStmts.nil
  have hPre1 := hPre st₁ rfl rfl rfl rfl
  have hPre2 := hPre st₂ (by rw [← hAg.pids]) (by rw [← hAg.pids]) hSeqEq hStartEq
  -- Common tail (7 statements: load Logics -> row -> row_minus_max -> numerator -> denominator -> softmax_output -> store Prob_Out)
  let logicOffOp : Op .nat [BLOCK_SIZE] := .castIntToNat (.add NumericDType.int .scalarL
    (.mul NumericDType.int Broadcast.nil (.ref .int [] "cur_head") (.castNatToInt (.constNat stride_logic_h)))
    (.mul NumericDType.int .scalarR
      (.add NumericDType.int .scalarL (.ref .int [] "cur_batch_in_all_start_index") (.ref .int [BLOCK_SIZE] "col_offsets"))
      (.castNatToInt (.constNat stride_logic_bs))))
  let probOffOp : Op .nat [BLOCK_SIZE] := .castIntToNat (.add NumericDType.int .scalarL
    (.mul NumericDType.int Broadcast.nil (.ref .int [] "cur_head") (.castNatToInt (.constNat stride_prob_h)))
    (.mul NumericDType.int .scalarR
      (.add NumericDType.int .scalarL (.ref .int [] "cur_batch_in_all_start_index") (.ref .int [BLOCK_SIZE] "col_offsets"))
      (.castNatToInt (.constNat stride_prob_bs))))
  let maskOp : Op .bool [BLOCK_SIZE] := .lt ComparableDType.int .scalarR (.ref .int [BLOCK_SIZE] "col_offsets") (.ref .int [] "cur_batch_seq_len")
  let logicOffV : Tile .nat [BLOCK_SIZE] := ⟨fun i => ((h : Int) * (stride_logic_h : Int) + (startLoc + (i.1.val : Int)) * (stride_logic_bs : Int)).toNat⟩
  let probOffV : Tile .nat [BLOCK_SIZE] := ⟨fun i => ((h : Int) * (stride_prob_h : Int) + (startLoc + (i.1.val : Int)) * (stride_prob_bs : Int)).toNat⟩
  let maskV : Tile .bool [BLOCK_SIZE] := ⟨fun i => decide ((i.1.val : Int) < seqLen)⟩
  have hEvalLogicOff : ∀ (u : BlockState),
      u.regs .int [] "cur_head" = some (Tile.scalar (h : Int)) →
      u.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar startLoc) →
      u.regs .int [BLOCK_SIZE] "col_offsets" = some colV →
      evalOp logicOffOp u = some logicOffV := by
    intro u hh hs hc
    unfold evalOp; simp [evalOp, hh, hs, hc, colV, logicOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.add, NumericDType.mul]
  have hEvalProbOff : ∀ (u : BlockState),
      u.regs .int [] "cur_head" = some (Tile.scalar (h : Int)) →
      u.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar startLoc) →
      u.regs .int [BLOCK_SIZE] "col_offsets" = some colV →
      evalOp probOffOp u = some probOffV := by
    intro u hh hs hc
    unfold evalOp; simp [evalOp, hh, hs, hc, colV, probOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.add, NumericDType.mul]
  have hEvalMask : ∀ (u : BlockState),
      u.regs .int [BLOCK_SIZE] "col_offsets" = some colV →
      u.regs .int [] "cur_batch_seq_len" = some (Tile.scalar seqLen) →
      evalOp maskOp u = some maskV := by
    intro u hc hq
    unfold evalOp; simp [hc, hq, colV, maskV, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt]
  have hTail : ∃ F₁ F₂,
      stepStmts (k.body.drop 5) u5₁ = some F₁ ∧ stepStmts (k.body.drop 5) u5₂ = some F₂ ∧
      BlockState.WriteWithin (tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE st₁.mem b h) u5₁ F₁ ∧
      BlockState.WriteWithin (tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE st₁.mem b h) u5₂ F₂ ∧
      F₁.AgreeOn (fun r o => tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE st₁.mem b h (r, o)) F₂ := by
    have hH5 : u5₁.regs .int [] "cur_head" = some (Tile.scalar (h : Int)) := by simp [u5₁, u4₁, u3₁, BlockState.setReg]
    have hS5 : u5₁.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar startLoc) := by simp [u5₁, BlockState.setReg]
    have hC5 : u5₁.regs .int [BLOCK_SIZE] "col_offsets" = some colV := by simp [u5₁, u4₁, u3₁, BlockState.setReg]
    have hQ5 : u5₁.regs .int [] "cur_batch_seq_len" = some (Tile.scalar seqLen) := by simp [u5₁, u4₁, BlockState.setReg]
    -- Step 6: load Logics (masked with -inf cast to dtype)
    have hOth : ∀ u : BlockState,
        evalOp (.broadcast (.castFloat .real dtype .negInf) [BLOCK_SIZE]) u =
          some ⟨fun _ => FloatDType.cast .real dtype (none : WithBot ℝ)⟩ := fun u => by
      unfold evalOp; unfold evalOp; simp
    have hLO1 := hEvalLogicOff u5₁ hH5 hS5 hC5
    have hLO2 := hEvalLogicOff u5₂ (by rw [← hAg5.regs]; exact hH5) (by rw [← hAg5.regs]; exact hS5) (by rw [← hAg5.regs]; exact hC5)
    have hM1 := hEvalMask u5₁ hC5 hQ5
    have hM2 := hEvalMask u5₂ (by rw [← hAg5.regs]; exact hC5) (by rw [← hAg5.regs]; exact hQ5)
    obtain ⟨vLd, hLd1, hLd2, _⟩ := evalOp_load_region_maskOther_agree (dt := dtype.toTileDType) (sh := [BLOCK_SIZE])
      (reg := Region.cast Logics) (off := logicOffOp) (m := maskOp)
      (oth := .broadcast (.castFloat .real dtype .negInf) [BLOCK_SIZE]) (pad := .zero)
      hLO1 hLO2 hM1 hM2 (hOth u5₁) (hOth u5₂)
      (fun i ha => hAg5.mem (Or.inr ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true ha, rfl⟩))
    let u6₁ := u5₁.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd
    let u6₂ := u5₂.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd
    have hAg6 : u6₁.AgreeOn _ u6₂ := hAg5.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd
    -- Steps 7..11: pure FP softmax (row, row_minus_max, numerator, denominator, softmax_output)
    obtain ⟨vRow, hRow1, hRow2, hAg7⟩ := stepStmt_assign_opaque_agree (d := .real) "row"
      (.castFloat dtype .real (.ref dtype.toTileDType [BLOCK_SIZE] "__veritile_load_0"))
      hAg6 (evalOp_ex_castFloat (src := dtype) (dst := .real) ⟨vLd, by simp [u6₁, BlockState.setReg]⟩)
      (by unfold Op.SafeAt; simp [Op.SafeAt])
    let u7₁ := u6₁.setReg "row" .real [BLOCK_SIZE] vRow
    let u7₂ := u6₂.setReg "row" .real [BLOCK_SIZE] vRow
    have hAg7' : u7₁.AgreeOn _ u7₂ := hAg7
    have hRowRef : ∃ v, evalOp (.ref .real [BLOCK_SIZE] "row") u7₁ = some v := ⟨vRow, by simp [u7₁, BlockState.setReg]⟩
    obtain ⟨vRmm, hRmm1, hRmm2, hAg8⟩ := stepStmt_assign_opaque_agree "row_minus_max"
      (.sub NumericDType.real .scalarR (.ref .real [BLOCK_SIZE] "row")
        (.reduceMax (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "row")))
      hAg7' (evalOp_ex_sub hRowRef (evalOp_ex_reduceMax (sh := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false hB hRowRef))
    let u8₁ := u7₁.setReg "row_minus_max" .real [BLOCK_SIZE] vRmm
    let u8₂ := u7₂.setReg "row_minus_max" .real [BLOCK_SIZE] vRmm
    have hAg8' : u8₁.AgreeOn _ u8₂ := hAg8
    obtain ⟨vNum, hNum1, hNum2, hAg9⟩ := stepStmt_assign_opaque_agree "numerator"
      (.exp (.ref .real [BLOCK_SIZE] "row_minus_max"))
      hAg8' (evalOp_ex_exp ⟨vRmm, by simp [u8₁, BlockState.setReg]⟩)
    let u9₁ := u8₁.setReg "numerator" .real [BLOCK_SIZE] vNum
    let u9₂ := u8₂.setReg "numerator" .real [BLOCK_SIZE] vNum
    have hAg9' : u9₁.AgreeOn _ u9₂ := hAg9
    obtain ⟨vDen, hDen1, hDen2, hAg10⟩ := stepStmt_assign_opaque_agree "denominator"
      (.reduceSum (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "numerator"))
      hAg9' (evalOp_ex_reduceSum (sh := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false ⟨vNum, by simp [u9₁, BlockState.setReg]⟩)
    let u10₁ := u9₁.setReg "denominator" .real [] vDen
    let u10₂ := u9₂.setReg "denominator" .real [] vDen
    have hAg10' : u10₁.AgreeOn _ u10₂ := hAg10
    obtain ⟨vOut, hOut1, hOut2, hAg11⟩ := stepStmt_assign_opaque_agree "softmax_output"
      (.div NumericDType.real .scalarR (.ref .real [BLOCK_SIZE] "numerator") (.ref .real [] "denominator"))
      hAg10' (evalOp_ex_div ⟨vNum, by simp [u10₁, u9₁, BlockState.setReg]⟩ ⟨vDen, by simp [u10₁, BlockState.setReg]⟩)
    let u11₁ := u10₁.setReg "softmax_output" .real [BLOCK_SIZE] vOut
    let u11₂ := u10₂.setReg "softmax_output" .real [BLOCK_SIZE] vOut
    have hAg11' : u11₁.AgreeOn _ u11₂ := hAg11
    -- Step 12: masked store to Prob_Out
    have hH11 : u11₁.regs .int [] "cur_head" = some (Tile.scalar (h : Int)) := by
      simp [u11₁, u10₁, u9₁, u8₁, u7₁, u6₁, BlockState.setReg, hH5]
    have hS11 : u11₁.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar startLoc) := by
      simp [u11₁, u10₁, u9₁, u8₁, u7₁, u6₁, BlockState.setReg, hS5]
    have hC11 : u11₁.regs .int [BLOCK_SIZE] "col_offsets" = some colV := by
      simp [u11₁, u10₁, u9₁, u8₁, u7₁, u6₁, BlockState.setReg, hC5]
    have hQ11 : u11₁.regs .int [] "cur_batch_seq_len" = some (Tile.scalar seqLen) := by
      simp [u11₁, u10₁, u9₁, u8₁, u7₁, u6₁, BlockState.setReg, hQ5]
    have hPO1 := hEvalProbOff u11₁ hH11 hS11 hC11
    have hPO2 := hEvalProbOff u11₂ (by rw [← hAg11'.regs]; exact hH11) (by rw [← hAg11'.regs]; exact hS11) (by rw [← hAg11'.regs]; exact hC11)
    have hM11_1 := hEvalMask u11₁ hC11 hQ11
    have hM11_2 := hEvalMask u11₂ (by rw [← hAg11'.regs]; exact hC11) (by rw [← hAg11'.regs]; exact hQ11)
    let vOutCast : Tile dtype.toTileDType [BLOCK_SIZE] := ⟨fun i => FloatDType.cast .real dtype (vOut.data i)⟩
    have hVal1 : evalOp (.castFloat .real dtype (.withPrecision .real .fp32 (.ref .real [BLOCK_SIZE] "softmax_output"))) u11₁ = some vOutCast := by
      unfold evalOp; unfold evalOp; simp [u11₁, BlockState.setReg, vOutCast]
    have hVal2 : evalOp (.castFloat .real dtype (.withPrecision .real .fp32 (.ref .real [BLOCK_SIZE] "softmax_output"))) u11₂ = some vOutCast :=
      (evalOp_pure_eq _ hAg11' (by solve_safeAt)).symm.trans hVal1
    have hSt := stepStmt_store_region_mask_agree (dt := dtype.toTileDType) (sh := [BLOCK_SIZE])
      (reg := Region.cast Prob_Out) (ov := probOffV) (vv := vOutCast) (mv := maskV)
      (own := tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE st₁.mem b h)
      hAg11' hVal1 hVal2 hM11_1 hM11_2 hPO1 hPO2
      (fun i ha => ⟨rfl, i.1.val, i.1.isLt, of_decide_eq_true ha, rfl⟩)
    obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, hAgF⟩ := hSt
    have hDrop : ∀ (u F : BlockState),
        evalOp (.load dtype.toTileDType (.region (Region.cast Logics) logicOffOp) (.maskOther maskOp (.broadcast (.castFloat .real dtype .negInf) [BLOCK_SIZE]))) u = some vLd →
        stepStmt (.assign .real [BLOCK_SIZE] "row" (.castFloat dtype .real (.ref dtype.toTileDType [BLOCK_SIZE] "__veritile_load_0"))) (u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd) = some ((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow) →
        stepStmt (.assign .real [BLOCK_SIZE] "row_minus_max" (.sub NumericDType.real .scalarR (.ref .real [BLOCK_SIZE] "row") (.reduceMax (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "row")))) ((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow) = some (((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow).setReg "row_minus_max" .real [BLOCK_SIZE] vRmm) →
        stepStmt (.assign .real [BLOCK_SIZE] "numerator" (.exp (.ref .real [BLOCK_SIZE] "row_minus_max"))) (((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow).setReg "row_minus_max" .real [BLOCK_SIZE] vRmm) = some ((((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow).setReg "row_minus_max" .real [BLOCK_SIZE] vRmm).setReg "numerator" .real [BLOCK_SIZE] vNum) →
        stepStmt (.assign .real [] "denominator" (.reduceSum (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "numerator"))) ((((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow).setReg "row_minus_max" .real [BLOCK_SIZE] vRmm).setReg "numerator" .real [BLOCK_SIZE] vNum) = some (((((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow).setReg "row_minus_max" .real [BLOCK_SIZE] vRmm).setReg "numerator" .real [BLOCK_SIZE] vNum).setReg "denominator" .real [] vDen) →
        stepStmt (.assign .real [BLOCK_SIZE] "softmax_output" (.div NumericDType.real .scalarR (.ref .real [BLOCK_SIZE] "numerator") (.ref .real [] "denominator"))) (((((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow).setReg "row_minus_max" .real [BLOCK_SIZE] vRmm).setReg "numerator" .real [BLOCK_SIZE] vNum).setReg "denominator" .real [] vDen) = some ((((((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow).setReg "row_minus_max" .real [BLOCK_SIZE] vRmm).setReg "numerator" .real [BLOCK_SIZE] vNum).setReg "denominator" .real [] vDen).setReg "softmax_output" .real [BLOCK_SIZE] vOut) →
        stepStmt (.store dtype.toTileDType [BLOCK_SIZE] (.region (Region.cast Prob_Out) probOffOp) (.castFloat .real dtype (.withPrecision .real .fp32 (.ref .real [BLOCK_SIZE] "softmax_output"))) (.mask maskOp)) ((((((u.setReg "__veritile_load_0" dtype.toTileDType [BLOCK_SIZE] vLd).setReg "row" .real [BLOCK_SIZE] vRow).setReg "row_minus_max" .real [BLOCK_SIZE] vRmm).setReg "numerator" .real [BLOCK_SIZE] vNum).setReg "denominator" .real [] vDen).setReg "softmax_output" .real [BLOCK_SIZE] vOut) = some F →
        stepStmts (k.body.drop 5) u = some F := by
      intro u F h6 h7 h8 h9 h10 h11 h12
      have hDropEq : k.body.drop 5 =
          [ .assign dtype.toTileDType [BLOCK_SIZE] "__veritile_load_0"
              (.load dtype.toTileDType (.region (Region.cast Logics) logicOffOp)
                (.maskOther maskOp (.broadcast (.castFloat .real dtype .negInf) [BLOCK_SIZE]))),
            .assign .real [BLOCK_SIZE] "row" (.castFloat dtype .real (.ref dtype.toTileDType [BLOCK_SIZE] "__veritile_load_0")),
            .assign .real [BLOCK_SIZE] "row_minus_max" (.sub NumericDType.real .scalarR (.ref .real [BLOCK_SIZE] "row")
              (.reduceMax (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "row"))),
            .assign .real [BLOCK_SIZE] "numerator" (.exp (.ref .real [BLOCK_SIZE] "row_minus_max")),
            .assign .real [] "denominator" (.reduceSum (shape := [BLOCK_SIZE]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_SIZE] "numerator")),
            .assign .real [BLOCK_SIZE] "softmax_output" (.div NumericDType.real .scalarR (.ref .real [BLOCK_SIZE] "numerator") (.ref .real [] "denominator")),
            .store dtype.toTileDType [BLOCK_SIZE] (.region (Region.cast Prob_Out) probOffOp)
              (.castFloat .real dtype (.withPrecision .real .fp32 (.ref .real [BLOCK_SIZE] "softmax_output"))) (.mask maskOp) ] := by
        cases commuted <;> cases dtype <;> rfl
      rw [hDropEq,
          stepStmts.cons_some (by unfold stepStmt; rw [h6]; rfl),
          stepStmts.cons_some (by exact h7),
          stepStmts.cons_some (by exact h8),
          stepStmts.cons_some (by exact h9),
          stepStmts.cons_some (by exact h10),
          stepStmts.cons_some (by exact h11),
          stepStmts.cons_some (by exact h12), stepStmts.nil]
    refine ⟨F₁, F₂,
      hDrop u5₁ F₁ hLd1 hRow1 hRmm1 hNum1 hDen1 hOut1 hSt1,
      hDrop u5₂ F₂ hLd2 hRow2 hRmm2 hNum2 hDen2 hOut2 hSt2,
      hW1, hW2, agreeOn_mono hAgF fun r o h => ?_⟩
    rcases h with ⟨hr, c, hc, hlt, ho⟩
    exact Or.inr ⟨(⟨c, hc⟩, PUnit.unit), decide_eq_true hlt, hr, ho⟩
  obtain ⟨F₁, F₂, hT1, hT2, hW1, hW2, hAgF⟩ := hTail
  have hSplit : k.body = k.body.take 5 ++ k.body.drop 5 := (List.take_append_drop 5 k.body).symm
  refine ⟨F₁, F₂, ?_, ?_, hW1, hW2, hAgF⟩
  · change stepStmts k.body st₁ = some F₁; rw [hSplit, stepStmts.append_some hPre1]; exact hT1
  · change stepStmts k.body st₂ = some F₂; rw [hSplit, stepStmts.append_some hPre2]; exact hT2

/-- Wrapper metadata layout invariant for `token_softmax_{llama,bloom}`: positive token stride,
non-negative batch start indices, pairwise non-overlapping batch token intervals
`[start[b], start[b] + seqlen[b])`, and a head stride covering every batch's token extent. -/
def tokenSoftmaxLayout (B_Start_Loc B_Seqlen : Region .int)
    (stride_start stride_length stride_prob_h stride_prob_bs batch : Nat)
    (m : RegionName → Nat → MemCell) : Prop :=
  0 < stride_prob_bs ∧
  (∀ b, b < batch → 0 ≤ readIntCell m (Region.cast B_Start_Loc) (b * stride_start)) ∧
  (∀ b₁ b₂, b₁ < batch → b₂ < batch → b₁ ≠ b₂ →
    readIntCell m (Region.cast B_Start_Loc) (b₁ * stride_start) +
      readIntCell m (Region.cast B_Seqlen) (b₁ * stride_length) ≤
      readIntCell m (Region.cast B_Start_Loc) (b₂ * stride_start) ∨
    readIntCell m (Region.cast B_Start_Loc) (b₂ * stride_start) +
      readIntCell m (Region.cast B_Seqlen) (b₂ * stride_length) ≤
      readIntCell m (Region.cast B_Start_Loc) (b₁ * stride_start)) ∧
  (∀ b, b < batch →
    (readIntCell m (Region.cast B_Start_Loc) (b * stride_start) +
      readIntCell m (Region.cast B_Seqlen) (b * stride_length)) * (stride_prob_bs : Int) ≤
      (stride_prob_h : Int))

private theorem tokenSoftmaxOwn_disjoint_of_layout
    (Prob_Out : RegionName) (B_Start_Loc B_Seqlen : Region .int)
    (stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE batch heads : Nat)
    (m : RegionName → Nat → MemCell)
    (hLay : tokenSoftmaxLayout B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs batch m) :
    ∀ i₁ i₂ : GridIndex ⟨[batch, heads]⟩, i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE m (i₁.toPids 0) (i₁.toPids 1))
        (tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE m (i₂.toPids 0) (i₂.toPids 1)) := by
  rcases hLay with ⟨hBs, hNN, hSeg, hHeadS⟩
  intro i₁ i₂ hne ⟨r, o⟩ h₁ h₂
  rcases h₁ with ⟨_, c₁, _, hlt₁, ho₁⟩
  rcases h₂ with ⟨_, c₂, _, hlt₂, ho₂⟩
  have hb₁ : i₁.toPids 0 < batch := grid2_pid0_lt i₁
  have hb₂ : i₂.toPids 0 < batch := grid2_pid0_lt i₂
  let st₁ := readIntCell m (Region.cast B_Start_Loc) (i₁.toPids 0 * stride_start)
  let st₂ := readIntCell m (Region.cast B_Start_Loc) (i₂.toPids 0 * stride_start)
  let len₁ := readIntCell m (Region.cast B_Seqlen) (i₁.toPids 0 * stride_length)
  let len₂ := readIntCell m (Region.cast B_Seqlen) (i₂.toPids 0 * stride_length)
  have hnn₁ : 0 ≤ st₁ := hNN _ hb₁
  have hnn₂ : 0 ≤ st₂ := hNN _ hb₂
  have hBsZ : (0 : Int) < (stride_prob_bs : Int) := Int.natCast_pos.mpr hBs
  have hx₁_ge : (0 : Int) ≤ (st₁ + (c₁ : Int)) * (stride_prob_bs : Int) :=
    Int.mul_nonneg (by omega) (by omega)
  have hx₂_ge : (0 : Int) ≤ (st₂ + (c₂ : Int)) * (stride_prob_bs : Int) :=
    Int.mul_nonneg (by omega) (by omega)
  have hx₁_lt : (st₁ + (c₁ : Int)) * (stride_prob_bs : Int) < (stride_prob_h : Int) := by
    have h1 : (st₁ + (c₁ : Int)) * (stride_prob_bs : Int) < (st₁ + len₁) * (stride_prob_bs : Int) :=
      Int.mul_lt_mul_of_pos_right (by omega) hBsZ
    have h2 := hHeadS _ hb₁
    exact lt_of_lt_of_le h1 h2
  have hx₂_lt : (st₂ + (c₂ : Int)) * (stride_prob_bs : Int) < (stride_prob_h : Int) := by
    have h1 : (st₂ + (c₂ : Int)) * (stride_prob_bs : Int) < (st₂ + len₂) * (stride_prob_bs : Int) :=
      Int.mul_lt_mul_of_pos_right (by omega) hBsZ
    have h2 := hHeadS _ hb₂
    exact lt_of_lt_of_le h1 h2
  have ha₁_ge : (0 : Int) ≤ (i₁.toPids 1 : Int) * (stride_prob_h : Int) + (st₁ + (c₁ : Int)) * (stride_prob_bs : Int) :=
    Int.add_nonneg (Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)) hx₁_ge
  have ha₂_ge : (0 : Int) ≤ (i₂.toPids 1 : Int) * (stride_prob_h : Int) + (st₂ + (c₂ : Int)) * (stride_prob_bs : Int) :=
    Int.add_nonneg (Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)) hx₂_ge
  have hToNatEq := ho₁.symm.trans ho₂
  have hIntEq : (i₁.toPids 1 : Int) * (stride_prob_h : Int) + (st₁ + (c₁ : Int)) * (stride_prob_bs : Int) =
      (i₂.toPids 1 : Int) * (stride_prob_h : Int) + (st₂ + (c₂ : Int)) * (stride_prob_bs : Int) := by
    have e1 := Int.toNat_of_nonneg ha₁_ge
    have e2 := Int.toNat_of_nonneg ha₂_ge
    rw [← e1, ← e2, hToNatEq]
  have hhEq : i₁.toPids 1 = i₂.toPids 1 := by
    by_contra hneH
    rcases Nat.lt_or_gt_of_ne hneH with hlt | hgt
    · have hle : ((i₁.toPids 1 + 1 : Nat) : Int) * (stride_prob_h : Int) ≤ (i₂.toPids 1 : Int) * (stride_prob_h : Int) :=
        Int.mul_le_mul_of_nonneg_right (by omega) (Int.natCast_nonneg _)
      rw [Int.natCast_add, Int.add_mul, Int.natCast_one, Int.one_mul] at hle
      omega
    · have hle : ((i₂.toPids 1 + 1 : Nat) : Int) * (stride_prob_h : Int) ≤ (i₁.toPids 1 : Int) * (stride_prob_h : Int) :=
        Int.mul_le_mul_of_nonneg_right (by omega) (Int.natCast_nonneg _)
      rw [Int.natCast_add, Int.add_mul, Int.natCast_one, Int.one_mul] at hle
      omega
  have hxEq : (st₁ + (c₁ : Int)) * (stride_prob_bs : Int) = (st₂ + (c₂ : Int)) * (stride_prob_bs : Int) := by
    rw [hhEq] at hIntEq; omega
  have hTokEq : st₁ + (c₁ : Int) = st₂ + (c₂ : Int) := Int.eq_of_mul_eq_mul_right (by omega) hxEq
  have hbEq : i₁.toPids 0 = i₂.toPids 0 := by
    by_contra hneB
    rcases hSeg _ _ hb₁ hb₂ hneB with h12 | h21 <;> omega
  exact hne (grid2_ext hbEq hhEq)

/-- Rows 10 & 11 (`token_softmax_{llama,bloom}`): every written cell lies in `Prob_Out`
within `[0, heads * stride_prob_h)`. -/
theorem token_softmax_foot_inBounds
    (Prob_Out : RegionName) (B_Start_Loc B_Seqlen : Region .int)
    (stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE batch heads : Nat)
    (m : RegionName → Nat → MemCell)
    (hLay : tokenSoftmaxLayout B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs batch m)
    (idx : GridIndex ⟨[batch, heads]⟩) (r : RegionName) (o : Nat)
    (ha : tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE m (idx.toPids 0) (idx.toPids 1) (r, o)) :
    o < regionAlloc Prob_Out (heads * stride_prob_h) r := by
  rcases hLay with ⟨hBs, hNN, _, hHeadS⟩
  rcases ha with ⟨rfl, c, _, hlt, rfl⟩
  have hb : idx.toPids 0 < batch := grid2_pid0_lt idx
  have hh : idx.toPids 1 < heads := grid2_pid1_lt idx
  have hBsZ : (0 : Int) < (stride_prob_bs : Int) := Int.natCast_pos.mpr hBs
  have hnn : 0 ≤ readIntCell m (Region.cast B_Start_Loc) (idx.toPids 0 * stride_start) := hNN _ hb
  have hxLt : (readIntCell m (Region.cast B_Start_Loc) (idx.toPids 0 * stride_start) + (c : Int)) * (stride_prob_bs : Int) < (stride_prob_h : Int) := by
    have h1 := Int.mul_lt_mul_of_pos_right (by omega : readIntCell m (Region.cast B_Start_Loc) (idx.toPids 0 * stride_start) + (c : Int) <
      readIntCell m (Region.cast B_Start_Loc) (idx.toPids 0 * stride_start) + readIntCell m (Region.cast B_Seqlen) (idx.toPids 0 * stride_length)) hBsZ
    exact lt_of_lt_of_le h1 (hHeadS _ hb)
  have hhS : ((idx.toPids 1 + 1 : Nat) : Int) * (stride_prob_h : Int) ≤ (heads : Int) * (stride_prob_h : Int) :=
    Int.mul_le_mul_of_nonneg_right (by omega) (Int.natCast_nonneg _)
  rw [Int.natCast_add, Int.add_mul, Int.natCast_one, Int.one_mul] at hhS
  have hTotLt : (idx.toPids 1 : Int) * (stride_prob_h : Int) +
      (readIntCell m (Region.cast B_Start_Loc) (idx.toPids 0 * stride_start) + (c : Int)) * (stride_prob_bs : Int) <
      ((heads * stride_prob_h : Nat) : Int) := by
    rw [Int.natCast_mul]; omega
  have hTotNN : (0 : Int) ≤ (idx.toPids 1 : Int) * (stride_prob_h : Int) +
      (readIntCell m (Region.cast B_Start_Loc) (idx.toPids 0 * stride_start) + (c : Int)) * (stride_prob_bs : Int) :=
    Int.add_nonneg (Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _))
      (Int.mul_nonneg (by omega) (Int.natCast_nonneg _))
  simp only [regionAlloc, ↓reduceIte]
  exact (Int.toNat_lt hTotNN).2 hTotLt

/-- Whole-grid indirect structural theorem for `token_softmax_llama` (`TokenSoftmaxLlama.Strided.sourceKernel`,
all `FloatDType` profiles) over any 2D grid `⟨[batch, heads]⟩`, with cross-program disjointness and
in-bounds writes derived arithmetically from `tokenSoftmaxLayout`. -/
theorem token_softmax_llama_structural (dtype : FloatDType)
    (Logics : RegionName) (B_Start_Loc B_Seqlen : Region .int) (Prob_Out : RegionName)
    (stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE batch heads : Nat)
    (hB : 0 < BLOCK_SIZE) (s : BlockState)
    (hLay : tokenSoftmaxLayout B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs batch s.mem) :
    GridStructuralIndirect
      (sourceKernel dtype Logics B_Start_Loc B_Seqlen Prob_Out
        stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgKernel
      ⟨[batch, heads]⟩
      (fun m idx => tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE m (idx.toPids 0) (idx.toPids 1))
      (fun idx => tokenSoftmaxRead Logics B_Start_Loc B_Seqlen stride_start stride_length stride_logic_h stride_logic_bs BLOCK_SIZE s.mem (idx.toPids 0) (idx.toPids 1))
      (regionAlloc Prob_Out (heads * stride_prob_h))
      s := by
  let k := (sourceKernel dtype Logics B_Start_Loc B_Seqlen Prob_Out
    stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[batch, heads]⟩),
      ProgramStructural k
        (tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE st.mem (idx.toPids 0) (idx.toPids 1))
        (tokenSoftmaxRead Logics B_Start_Loc B_Seqlen stride_start stride_length stride_logic_h stride_logic_bs BLOCK_SIZE st.mem (idx.toPids 0) (idx.toPids 1))
        (st.withGridIndex idx) := by
    intro st idx
    obtain ⟨F, _, hE, _, hW, _, _⟩ := token_softmax_body_lockstep false dtype Logics B_Start_Loc B_Seqlen Prob_Out
      stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE hB
      (st.withGridIndex idx) (st.withGridIndex idx) (BlockState.AgreeOn.refl _ _)
    refine ⟨F, hE, hW, fun m hAgree => ?_⟩
    have hAg : (st.withGridIndex idx).AgreeOn (fun r o =>
        tokenSoftmaxRead Logics B_Start_Loc B_Seqlen stride_start stride_length stride_logic_h stride_logic_bs BLOCK_SIZE
          st.mem (idx.toPids 0) (idx.toPids 1) (r, o)) { st.withGridIndex idx with mem := m } :=
      ⟨fun r o h => (hAgree r o h).symm, rfl, rfl, rfl, rfl⟩
    obtain ⟨F₁, F₂, hE1, hE2, _, _, hOut⟩ := token_softmax_body_lockstep false dtype Logics B_Start_Loc B_Seqlen Prob_Out
      stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE hB
      (st.withGridIndex idx) { st.withGridIndex idx with mem := m } hAg
    have hEq : F₁ = F := Option.some.inj (hE1.symm.trans hE)
    subst hEq
    exact ⟨F₂, hE2, fun r o hOwn => (hOut.mem hOwn).symm⟩
  refine GridStructuralIndirect.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_)
    (tokenSoftmaxOwn_disjoint_of_layout Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE batch heads s.mem hLay)
    (token_softmax_foot_inBounds Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE batch heads s.mem hLay)
  have hP := hProg st idx
  have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
  rw [hEq]; exact hP.choose_spec.2.1

/-- Whole-grid indirect structural theorem for `token_softmax_bloom` on the shared original
`_fwd_kernel_token_softmax` (`TokenSoftmaxLlama.Strided.sourceKernel`, whose quoted Python body
matches `token_softmax_bloom.py:10-32` verbatim, all `FloatDType` profiles). -/
theorem token_softmax_bloom_structural (dtype : FloatDType)
    (Logics : RegionName) (B_Start_Loc B_Seqlen : Region .int) (Prob_Out : RegionName)
    (stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE batch heads : Nat)
    (hB : 0 < BLOCK_SIZE) (s : BlockState)
    (hLay : tokenSoftmaxLayout B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs batch s.mem) :
    GridStructuralIndirect
      (sourceKernel dtype Logics B_Start_Loc B_Seqlen Prob_Out
        stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgKernel
      ⟨[batch, heads]⟩
      (fun m idx => tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE m (idx.toPids 0) (idx.toPids 1))
      (fun idx => tokenSoftmaxRead Logics B_Start_Loc B_Seqlen stride_start stride_length stride_logic_h stride_logic_bs BLOCK_SIZE s.mem (idx.toPids 0) (idx.toPids 1))
      (regionAlloc Prob_Out (heads * stride_prob_h))
      s :=
  token_softmax_llama_structural dtype Logics B_Start_Loc B_Seqlen Prob_Out
    stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE batch heads hB s hLay

/-- Extra whole-grid indirect structural theorem for `token_softmax_bloom`'s index-commuted
candidate (`TokenSoftmaxBloom.indexCommutedSource`, all `FloatDType` profiles). -/
theorem token_softmax_bloom_candidate_structural (dtype : FloatDType)
    (Logics : RegionName) (B_Start_Loc B_Seqlen : Region .int) (Prob_Out : RegionName)
    (stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE batch heads : Nat)
    (hB : 0 < BLOCK_SIZE) (s : BlockState)
    (hLay : tokenSoftmaxLayout B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs batch s.mem) :
    GridStructuralIndirect
      (indexCommutedSource dtype Logics B_Start_Loc B_Seqlen Prob_Out
        stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgKernel
      ⟨[batch, heads]⟩
      (fun m idx => tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE m (idx.toPids 0) (idx.toPids 1))
      (fun idx => tokenSoftmaxRead Logics B_Start_Loc B_Seqlen stride_start stride_length stride_logic_h stride_logic_bs BLOCK_SIZE s.mem (idx.toPids 0) (idx.toPids 1))
      (regionAlloc Prob_Out (heads * stride_prob_h))
      s := by
  let k := (indexCommutedSource dtype Logics B_Start_Loc B_Seqlen Prob_Out
    stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[batch, heads]⟩),
      ProgramStructural k
        (tokenSoftmaxOwn Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE st.mem (idx.toPids 0) (idx.toPids 1))
        (tokenSoftmaxRead Logics B_Start_Loc B_Seqlen stride_start stride_length stride_logic_h stride_logic_bs BLOCK_SIZE st.mem (idx.toPids 0) (idx.toPids 1))
        (st.withGridIndex idx) := by
    intro st idx
    obtain ⟨F, _, hE, _, hW, _, _⟩ := token_softmax_body_lockstep true dtype Logics B_Start_Loc B_Seqlen Prob_Out
      stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE hB
      (st.withGridIndex idx) (st.withGridIndex idx) (BlockState.AgreeOn.refl _ _)
    refine ⟨F, hE, hW, fun m hAgree => ?_⟩
    have hAg : (st.withGridIndex idx).AgreeOn (fun r o =>
        tokenSoftmaxRead Logics B_Start_Loc B_Seqlen stride_start stride_length stride_logic_h stride_logic_bs BLOCK_SIZE
          st.mem (idx.toPids 0) (idx.toPids 1) (r, o)) { st.withGridIndex idx with mem := m } :=
      ⟨fun r o h => (hAgree r o h).symm, rfl, rfl, rfl, rfl⟩
    obtain ⟨F₁, F₂, hE1, hE2, _, _, hOut⟩ := token_softmax_body_lockstep true dtype Logics B_Start_Loc B_Seqlen Prob_Out
      stride_start stride_length stride_logic_h stride_logic_bs stride_prob_h stride_prob_bs BLOCK_SIZE hB
      (st.withGridIndex idx) { st.withGridIndex idx with mem := m } hAg
    have hEq : F₁ = F := Option.some.inj (hE1.symm.trans hE)
    subst hEq
    exact ⟨F₂, hE2, fun r o hOwn => (hOut.mem hOwn).symm⟩
  refine GridStructuralIndirect.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_)
    (tokenSoftmaxOwn_disjoint_of_layout Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE batch heads s.mem hLay)
    (token_softmax_foot_inBounds Prob_Out B_Start_Loc B_Seqlen stride_start stride_length stride_prob_h stride_prob_bs BLOCK_SIZE batch heads s.mem hLay)
  have hP := hProg st idx
  have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
  rw [hEq]; exact hP.choose_spec.2.1

end TokenSoftmaxRows

/-! ## Section 8: `softmax_reducev` (Row 8)

Covers `SoftmaxReduceVNegInfChecked.FPValue.typedKernel` across ALL `dtype : FloatDType`
profiles over any 2D grid `⟨[batch, heads]⟩`.
- Unlike `token_softmax_*`, `softmax_reducev`'s write footprint on `Out` is 100% static
  (`cur_batch * stride_obs + cur_head * stride_oh + d * stride_od`, `d < BLOCK_DMODEL`),
  independent of memory contents. Hence it satisfies unmodified `GridStructural`.
- Its read domain `softmaxReduceVRead` is tight and data-dependent over `B_Seqlen`,
  `B_Start_Loc`, `B_Loc` (active tokens `t < seqLen`), `Logics` (active tokens `t < seqLen`),
  and `V` (only the `(h, vIdx(t), d)` slices referenced by `B_Loc`), structured as a
  depth-3 balanced binary disjunction. -/

section SoftmaxReduceVRow
open VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.FPValue

/-- Exact `toAlgorithm?` projection for `softmax_reducev` across all `FloatDType` profiles. -/
theorem softmax_reducev_toAlgorithm_ok (dtype : FloatDType)
    (Logics V Out B_Loc B_Start_Loc B_Seqlen : RegionName)
    (max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
      stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N : Nat)
    (other_kv_index : Int) :
    (typedKernel dtype Logics V Out B_Loc B_Start_Loc B_Seqlen
      max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
      stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index).toAlgorithm? =
      .ok (typedKernel dtype Logics V Out B_Loc B_Start_Loc B_Seqlen
        max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
        stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index).toAlgKernel := by
  cases dtype <;> rfl

def softmaxReduceVOwn (Out : RegionName) (stride_obs stride_oh stride_od BLOCK_DMODEL b h : Nat) : WriteFootprint :=
  fun cell => cell.1 = Out ∧ ∃ d, d < BLOCK_DMODEL ∧ cell.2 = b * stride_obs + h * stride_oh + d * stride_od

def softmaxReduceVRead (Logics V B_Loc B_Start_Loc B_Seqlen : RegionName)
    (max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
      stride_b_loc_b stride_b_loc_s BLOCK_DMODEL : Nat)
    (m : RegionName → Nat → MemCell) (b h : Nat) : WriteFootprint :=
  let seqLen := readIntCell m B_Seqlen b
  let startLoc := readIntCell m B_Start_Loc b
  let offBLoc : Int := ((b * stride_b_loc_b : Nat) : Int) + ((max_input_len : Int) - seqLen) * (stride_b_loc_s : Int)
  fun cell =>
    ((cell = (B_Seqlen, b) ∨ cell = (B_Start_Loc, b)) ∨
      (cell.1 = B_Loc ∧ ∃ t : Nat, (t : Int) < seqLen ∧
        cell.2 = (offBLoc + (t : Int) * (stride_b_loc_s : Int)).toNat)) ∨
    ((cell.1 = Logics ∧ ∃ t : Nat, (t : Int) < seqLen ∧
        cell.2 = (((h * stride_logic_h : Nat) : Int) + (startLoc + (t : Int)) * (stride_logic_bs : Int)).toNat) ∨
      (cell.1 = V ∧ ∃ t : Nat, ∃ d : Nat, (t : Int) < seqLen ∧ d < BLOCK_DMODEL ∧
        cell.2 = h * stride_vh + d * stride_vd +
          (readIntCell m B_Loc (offBLoc + (t : Int) * (stride_b_loc_s : Int)).toNat * (stride_vbs : Int)).toNat))

private def softmaxReduceVLoopBody (Logics V Out B_Loc B_Start_Loc B_Seqlen : RegionName)
    (max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
      stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N : Nat)
    (other_kv_index : Int) : List Stmt :=
  match (typedKernel .fp32 Logics V Out B_Loc B_Start_Loc B_Seqlen
      max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
      stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index).toAlgKernel.body.drop 12 with
  | (.forRangeInt _ _ _ _ body) :: _ => body
  | _ => []

private theorem softmax_reducev_loop_lockstep
    (Logics V Out B_Loc B_Start_Loc B_Seqlen : RegionName)
    (max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
      stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N : Nat)
    (other_kv_index : Int) (b h : Nat) (hBN : 0 < BLOCK_N)
    (m0 : RegionName → Nat → MemCell) :
    let seqLen := readIntCell m0 B_Seqlen b
    let startLoc := readIntCell m0 B_Start_Loc b
    let offBLoc : Int := ((b * stride_b_loc_b : Nat) : Int) + ((max_input_len : Int) - seqLen) * (stride_b_loc_s : Int)
    let vPtrsV : Tile .ptr [1, BLOCK_DMODEL] := ⟨fun i => (V, h * stride_vh + i.2.1.val * stride_vd)⟩
    ∀ (rem cur : Nat) (_ : rem = (seqLen - (cur : Int)).toNat) (s₁ s₂ : BlockState)
      (em0 es0 : Tile .real []) (acc0 : Tile .real [BLOCK_DMODEL]),
      s₁.mem = m0 →
      s₁.AgreeOn (fun r o => softmaxReduceVRead Logics V B_Loc B_Start_Loc B_Seqlen
        max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
        stride_b_loc_b stride_b_loc_s BLOCK_DMODEL m0 b h (r, o)) s₂ →
      s₁.regs .nat [] "cur_batch" = some (Tile.scalar b) →
      s₁.regs .nat [] "cur_head" = some (Tile.scalar h) →
      s₁.regs .int [] "cur_batch_seq_len" = some (Tile.scalar seqLen) →
      s₁.regs .int [] "cur_batch_start_loc" = some (Tile.scalar startLoc) →
      s₁.regs .nat [BLOCK_N] "offs_n" = some (Tile.vec fun i => i.val) →
      s₁.regs .nat [BLOCK_DMODEL] "offs_d" = some (Tile.vec fun i => i.val) →
      s₁.regs .int [] "off_b_loc" = some (Tile.scalar offBLoc) →
      s₁.regs .ptr [1, BLOCK_DMODEL] "v_ptrs" = some vPtrsV →
      s₁.regs .real [] "e_max" = some em0 →
      s₁.regs .real [] "e_sum" = some es0 →
      s₁.regs .real [BLOCK_DMODEL] "acc" = some acc0 →
      ∃ F₁ F₂ esF accF,
        stepForRangeIntAux "start_n" (cur : Int) seqLen BLOCK_N
          (softmaxReduceVLoopBody Logics V Out B_Loc B_Start_Loc B_Seqlen
            max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
            stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index) s₁ = some F₁ ∧
        stepForRangeIntAux "start_n" (cur : Int) seqLen BLOCK_N
          (softmaxReduceVLoopBody Logics V Out B_Loc B_Start_Loc B_Seqlen
            max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
            stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index) s₂ = some F₂ ∧
        F₁.mem = s₁.mem ∧ F₂.mem = s₂.mem ∧
        F₁.AgreeOn (fun r o => softmaxReduceVRead Logics V B_Loc B_Start_Loc B_Seqlen
          max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
          stride_b_loc_b stride_b_loc_s BLOCK_DMODEL m0 b h (r, o)) F₂ ∧
        F₁.regs .nat [] "cur_batch" = some (Tile.scalar b) ∧
        F₁.regs .nat [] "cur_head" = some (Tile.scalar h) ∧
        F₁.regs .nat [BLOCK_DMODEL] "offs_d" = some (Tile.vec fun i => i.val) ∧
        F₁.regs .real [] "e_sum" = some esF ∧
        F₁.regs .real [BLOCK_DMODEL] "acc" = some accF := by
  intro seqLen startLoc offBLoc vPtrsV rem
  induction rem using Nat.strong_induction_on with
  | h rem ih =>
    intro cur hrem s₁ s₂ em0 es0 acc0 hm0 hAg hCB hCH hSL hST hON hOD hOBL hVP hEM hES hACC
    have hBne : BLOCK_N ≠ 0 := Nat.ne_of_gt hBN
    by_cases hlt : (cur : Int) < seqLen
    · rw [stepForRangeIntAux_lt hBne hlt, stepForRangeIntAux_lt hBne hlt]
      let u0₁ := s₁.setReg "start_n" .int [] (Tile.scalar (cur : Int))
      let u0₂ := s₂.setReg "start_n" .int [] (Tile.scalar (cur : Int))
      have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg "start_n" .int [] (Tile.scalar (cur : Int))
      have hStartN1 : stepStmt (.assign .int [] "start_n" (.ref .int [] "start_n")) u0₁ = some u0₁ := by
        simp only [stepStmt, evalOp_ref, u0₁, BlockState.setReg_same, Bind.bind, Option.bind, Option.some.injEq]
        cases s₁; simp only [BlockState.setReg, BlockState.mk.injEq, true_and, and_true]
        funext dt sh nm; by_cases hnm : nm = "start_n" <;> simp [hnm]
      have hStartN2 : stepStmt (.assign .int [] "start_n" (.ref .int [] "start_n")) u0₂ = some u0₂ := by
        simp only [stepStmt, evalOp_ref, u0₂, BlockState.setReg_same, Bind.bind, Option.bind, Option.some.injEq]
        cases s₂; simp only [BlockState.setReg, BlockState.mk.injEq, true_and, and_true]
        funext dt sh nm; by_cases hnm : nm = "start_n" <;> simp [hnm]
      let maskOp : Op .bool [BLOCK_N] :=
        .lt ComparableDType.int .scalarR
          (.add NumericDType.int .scalarL (.ref .int [] "start_n") (.castNatToInt (.ref .nat [BLOCK_N] "offs_n")))
          (.ref .int [] "cur_batch_seq_len")
      let maskV : Tile .bool [BLOCK_N] := ⟨fun i => decide (((cur + i.1.val : Nat) : Int) < seqLen)⟩
      let blOffOp : Op .nat [BLOCK_N] :=
        .castIntToNat (.add NumericDType.int .scalarL (.ref .int [] "off_b_loc")
          (.mul NumericDType.int .scalarR
            (.add NumericDType.int .scalarL (.ref .int [] "start_n") (.castNatToInt (.ref .nat [BLOCK_N] "offs_n")))
            (.castNatToInt (.constNat stride_b_loc_s))))
      let blOffV : Tile .nat [BLOCK_N] := ⟨fun i => (offBLoc + ((cur + i.1.val : Nat) : Int) * (stride_b_loc_s : Int)).toNat⟩
      let lgOffOp : Op .nat [BLOCK_N] :=
        .castIntToNat (.add NumericDType.int .scalarL
          (.castNatToInt (.mul NumericDType.nat Broadcast.nil (.ref .nat [] "cur_head") (.constNat stride_logic_h)))
          (.mul NumericDType.int .scalarR
            (.add NumericDType.int .scalarL
              (.add NumericDType.int Broadcast.nil (.ref .int [] "cur_batch_start_loc") (.ref .int [] "start_n"))
              (.castNatToInt (.ref .nat [BLOCK_N] "offs_n")))
            (.castNatToInt (.constNat stride_logic_bs))))
      let lgOffV : Tile .nat [BLOCK_N] :=
        ⟨fun i => (((h * stride_logic_h : Nat) : Int) + (startLoc + ((cur + i.1.val : Nat) : Int)) * (stride_logic_bs : Int)).toNat⟩
      have hEvalMask : ∀ (u : BlockState),
          u.regs .int [] "start_n" = some (Tile.scalar (cur : Int)) →
          u.regs .nat [BLOCK_N] "offs_n" = some (Tile.vec fun i => i.val) →
          u.regs .int [] "cur_batch_seq_len" = some (Tile.scalar seqLen) →
          evalOp maskOp u = some maskV := by
        intro u hsn hon hsl
        unfold evalOp; simp only [evalOp, hsn, hon, hsl, Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
        apply tile_ext; intro i
        simp only [maskV, Tile.cop, Tile.bop, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.add, ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
        push_cast; rfl
      have hEvalBL : evalOp blOffOp u0₁ = some blOffV := by
        have hsn : u0₁.regs .int [] "start_n" = some (Tile.scalar (cur : Int)) := by simp [u0₁, BlockState.setReg]
        have hon : u0₁.regs .nat [BLOCK_N] "offs_n" = some (Tile.vec fun i => i.val) := by simp [u0₁, BlockState.setReg, hON]
        have hobl : u0₁.regs .int [] "off_b_loc" = some (Tile.scalar offBLoc) := by simp [u0₁, BlockState.setReg, hOBL]
        unfold evalOp; simp only [evalOp, hsn, hon, hobl, Bind.bind, Option.bind, Option.some.injEq]
        apply tile_ext; intro i
        simp only [blOffV, Tile.bop, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast]
        push_cast; rfl
      have hEvalBL2 : evalOp blOffOp u0₂ = some blOffV := (evalOp_pure_eq blOffOp hAg0 (by simp [blOffOp, Op.SafeAt])).symm.trans hEvalBL
      have hM01 := hEvalMask u0₁ (by simp [u0₁, BlockState.setReg]) (by simp [u0₁, BlockState.setReg, hON]) (by simp [u0₁, BlockState.setReg, hSL])
      have hM02 := (evalOp_pure_eq maskOp hAg0 (by simp [maskOp, Op.SafeAt])).symm.trans hM01
      -- Step 2: load v_index from B_Loc
      obtain ⟨vIdxV, hVIdx1, hVIdx2, hvIdxDef⟩ := evalOp_load_region_maskOther_agree (dt := .int) (sh := [BLOCK_N])
        (reg := Region.cast B_Loc) (off := blOffOp) (m := maskOp) (oth := .broadcast (.constInt 0) [BLOCK_N]) (pad := .zero)
        (otv := ⟨fun _ => 0⟩) hEvalBL hEvalBL2 hM01 hM02 (by simp) (by simp)
        (fun i ha => hAg0.mem (Or.inl (Or.inr ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)))
      let u1₁ := u0₁.setReg "v_index" .int [BLOCK_N] vIdxV
      let u1₂ := u0₂.setReg "v_index" .int [BLOCK_N] vIdxV
      have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg "v_index" .int [BLOCK_N] vIdxV
      -- Step 3: load qk from Logics
      have hEvalLG1 : evalOp lgOffOp u1₁ = some lgOffV := by
        have hch : u1₁.regs .nat [] "cur_head" = some (Tile.scalar h) := by simp [u1₁, u0₁, BlockState.setReg, hCH]
        have hst : u1₁.regs .int [] "cur_batch_start_loc" = some (Tile.scalar startLoc) := by simp [u1₁, u0₁, BlockState.setReg, hST]
        have hsn : u1₁.regs .int [] "start_n" = some (Tile.scalar (cur : Int)) := by simp [u1₁, u0₁, BlockState.setReg]
        have hon : u1₁.regs .nat [BLOCK_N] "offs_n" = some (Tile.vec fun i => i.val) := by simp [u1₁, u0₁, BlockState.setReg, hON]
        unfold evalOp; simp only [evalOp, hch, hst, hsn, hon, Bind.bind, Option.bind, Option.some.injEq]
        apply tile_ext; intro i
        simp only [lgOffV, Tile.bop, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast]
        push_cast; congr 1; ring
      have hEvalLG2 : evalOp lgOffOp u1₂ = some lgOffV := (evalOp_pure_eq lgOffOp hAg1 (by simp [lgOffOp, Op.SafeAt])).symm.trans hEvalLG1
      have hM11 := hEvalMask u1₁ (by simp [u1₁, u0₁, BlockState.setReg]) (by simp [u1₁, u0₁, BlockState.setReg, hON]) (by simp [u1₁, u0₁, BlockState.setReg, hSL])
      have hM12 := (evalOp_pure_eq maskOp hAg1 (by simp [maskOp, Op.SafeAt])).symm.trans hM11
      obtain ⟨vQK, hQK1, hQK2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [BLOCK_N])
        (reg := Logics) (off := lgOffOp) (m := maskOp) (oth := .broadcast .negInf [BLOCK_N]) (pad := .zero)
        (otv := ⟨fun _ => none⟩) hEvalLG1 hEvalLG2 hM11 hM12 (by simp) (by simp)
        (fun i ha => hAg1.mem (Or.inr (Or.inl ⟨rfl, cur + i.1.val, of_decide_eq_true ha, rfl⟩)))
      let u2₁ := u1₁.setReg "qk" .real [BLOCK_N] vQK
      let u2₂ := u1₂.setReg "qk" .real [BLOCK_N] vQK
      have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg "qk" .real [BLOCK_N] vQK
      -- Steps 4..8: pure online-softmax updates (n_e_max, n_e_max, old_scale, p, e_sum)
      obtain ⟨vNM1, hNM1a, hNM1b, hAg3⟩ := stepStmt_assign_opaque_agree (d := .real) "n_e_max"
        (.maximumFloat .real Broadcast.nil (.reduceMax (shape := [BLOCK_N]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_N] "qk")) (.ref .real [] "e_max"))
        hAg2 (evalOp_ex_maximumFloat (d := .real) (evalOp_ex_reduceMax (sh := [BLOCK_N]) ⟨0, Nat.zero_lt_one⟩ false hBN ⟨vQK, by simp [u2₁, BlockState.setReg]⟩)
          ⟨em0, by simp [u2₁, u1₁, u0₁, BlockState.setReg, hEM]⟩)
      let u3₁ := u2₁.setReg "n_e_max" .real [] vNM1
      let u3₂ := u2₂.setReg "n_e_max" .real [] vNM1
      have hAg3' : u3₁.AgreeOn _ u3₂ := hAg3
      obtain ⟨vNM2, hNM2a, hNM2b, hAg4⟩ := stepStmt_assign_opaque_agree (d := .real) "n_e_max"
        (.maximumFloat .real Broadcast.nil (.ref .real [] "n_e_max") (.const (-340282346638528859811704183484516925440.0)))
        hAg3' (evalOp_ex_maximumFloat (d := .real) ⟨vNM1, by simp [u3₁, BlockState.setReg]⟩ evalOp_ex_const)
      let u4₁ := u3₁.setReg "n_e_max" .real [] vNM2
      let u4₂ := u3₂.setReg "n_e_max" .real [] vNM2
      have hAg4' : u4₁.AgreeOn _ u4₂ := hAg4
      obtain ⟨vOS, hOSa, hOSb, hAg5⟩ := stepStmt_assign_opaque_agree "old_scale"
        (.exp (.sub NumericDType.real Broadcast.nil (.ref .real [] "e_max") (.ref .real [] "n_e_max")))
        hAg4' (evalOp_ex_exp (evalOp_ex_sub ⟨em0, by simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hEM]⟩ ⟨vNM2, by simp [u4₁, BlockState.setReg]⟩))
      let u5₁ := u4₁.setReg "old_scale" .real [] vOS
      let u5₂ := u4₂.setReg "old_scale" .real [] vOS
      have hAg5' : u5₁.AgreeOn _ u5₂ := hAg5
      obtain ⟨vP, hPa, hPb, hAg6⟩ := stepStmt_assign_opaque_agree "p"
        (.exp (.sub NumericDType.real .scalarR (.ref .real [BLOCK_N] "qk") (.ref .real [] "n_e_max")))
        hAg5' (evalOp_ex_exp (evalOp_ex_sub ⟨vQK, by simp [u5₁, u4₁, u3₁, u2₁, BlockState.setReg]⟩ ⟨vNM2, by simp [u5₁, u4₁, BlockState.setReg]⟩))
      let u6₁ := u5₁.setReg "p" .real [BLOCK_N] vP
      let u6₂ := u5₂.setReg "p" .real [BLOCK_N] vP
      have hAg6' : u6₁.AgreeOn _ u6₂ := hAg6
      obtain ⟨vES1, hESa, hESb, hAg7⟩ := stepStmt_assign_opaque_agree "e_sum"
        (.add NumericDType.real Broadcast.nil
          (.mul NumericDType.real Broadcast.nil (.ref .real [] "e_sum") (.ref .real [] "old_scale"))
          (.reduceSum (shape := [BLOCK_N]) ⟨0, Nat.zero_lt_one⟩ false (.ref .real [BLOCK_N] "p")))
        hAg6' (evalOp_ex_add (evalOp_ex_mul ⟨es0, by simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hES]⟩
          ⟨vOS, by simp [u6₁, u5₁, BlockState.setReg]⟩)
          (evalOp_ex_reduceSum (sh := [BLOCK_N]) ⟨0, Nat.zero_lt_one⟩ false ⟨vP, by simp [u6₁, BlockState.setReg]⟩))
      let u7₁ := u6₁.setReg "e_sum" .real [] vES1
      let u7₂ := u6₂.setReg "e_sum" .real [] vES1
      have hAg7' : u7₁.AgreeOn _ u7₂ := hAg7
      -- Step 9: indirect load of V at `v_ptrs + v_index[:, None] * stride_vbs`
      let vPtrOp : Op .ptr [BLOCK_N, BLOCK_DMODEL] :=
        .ptrAdd Broadcast.nil.consR.consL (.ref .ptr [1, BLOCK_DMODEL] "v_ptrs")
          (.castIntToNat (.mul NumericDType.int .scalarR
            (.expandDim (shape := [BLOCK_N]) ⟨1, by simp⟩ (.ref .int [BLOCK_N] "v_index"))
            (.castNatToInt (.constNat stride_vbs))))
      let vPtrVal : Tile .ptr [BLOCK_N, BLOCK_DMODEL] :=
        ⟨fun i => (V, h * stride_vh + i.2.1.val * stride_vd + (vIdxV.data (i.1, PUnit.unit) * (stride_vbs : Int)).toNat)⟩
      have hVPtr1 : evalOp vPtrOp u7₁ = some vPtrVal := by
        have hvp : u7₁.regs .ptr [1, BLOCK_DMODEL] "v_ptrs" = some vPtrsV := by
          simp [u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hVP]
        have hvi : u7₁.regs .int [BLOCK_N] "v_index" = some vIdxV := by
          simp [u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, BlockState.setReg]
        have hExp : evalOp (shape := [BLOCK_N, 1]) (.expandDim (shape := [BLOCK_N]) ⟨1, by simp⟩ (.ref .int [BLOCK_N] "v_index")) u7₁ =
            some (Tile.expandDim ⟨1, by simp⟩ vIdxV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ (.ref .int [BLOCK_N] "v_index") u7₁ (by simp [hvi])
        dsimp only [vPtrOp]
        simp only [evalOp, hvp, hExp, Bind.bind, Option.bind, Option.some.injEq]
        apply tile_ext; intro i
        simp only [vPtrVal, vPtrsV, Tile.ptrAdd, Tile.bop, Tile.expandDim,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data, NumericDType.mul, Int.ofNat_eq_natCast]; rfl
      have hVPtr2 : evalOp vPtrOp u7₂ = some vPtrVal :=
        (evalOp_pure_eq vPtrOp hAg7' (by dsimp only [vPtrOp]; solve_safeAt)).symm.trans hVPtr1
      let vMaskOp : Op .bool [BLOCK_N, BLOCK_DMODEL] :=
        .remap [BLOCK_N, BLOCK_DMODEL] Broadcast.nil.consL.consSame.leftIndex
          (.expandDim (shape := [BLOCK_N]) ⟨1, by simp⟩ maskOp)
      let vMaskVal : Tile .bool [BLOCK_N, BLOCK_DMODEL] := ⟨fun i => maskV.data (i.1, PUnit.unit)⟩
      have hM71 := hEvalMask u7₁ (by simp [u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg])
        (by simp [u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hON])
        (by simp [u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hSL])
      have hVM1 : evalOp vMaskOp u7₁ = some vMaskVal := by
        have hExpM : evalOp (shape := [BLOCK_N, 1]) (.expandDim (shape := [BLOCK_N]) ⟨1, by simp⟩ maskOp) u7₁ =
            some (Tile.expandDim ⟨1, by simp⟩ maskV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ maskOp u7₁ hM71
        dsimp only [vMaskOp]; rw [evalOp, hExpM]; rfl
      have hVM2 : evalOp vMaskOp u7₂ = some vMaskVal :=
        (evalOp_pure_eq vMaskOp hAg7' (by dsimp only [vMaskOp, maskOp]; solve_safeAt)).symm.trans hVM1
      obtain ⟨vV, hV1, hV2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BLOCK_N, BLOCK_DMODEL])
        (ptr := vPtrOp) (m := vMaskOp) (oth := .broadcast (.const 0.0) [BLOCK_N, BLOCK_DMODEL]) (pad := .zero)
        (pv := vPtrVal) (mv := vMaskVal) (ov := ⟨fun _ => some 0.0⟩)
        hVPtr1 hVPtr2 hVM1 hVM2 (by simp) (by simp)
        (fun i ha => by
          have ha' : maskV.data (i.1, PUnit.unit) = true := ha
          have hvIdxEq : vIdxV.data (i.1, PUnit.unit) = readIntCell m0 B_Loc (blOffV.data (i.1, PUnit.unit)) := by
            rw [hvIdxDef]; simp only [ha', ↓reduceIte, readMemValue_int_eq, u0₁, BlockState.setReg, hm0]; rfl
          have hCell : (vPtrVal.data i).1 = V ∧ (vPtrVal.data i).2 = h * stride_vh + i.2.1.val * stride_vd +
              (readIntCell m0 B_Loc (offBLoc + ((cur + i.1.val : Nat) : Int) * (stride_b_loc_s : Int)).toNat * (stride_vbs : Int)).toNat := by
            simp only [vPtrVal, hvIdxEq, blOffV, true_and]
          exact hAg7'.mem (Or.inr (Or.inr ⟨hCell.1, cur + i.1.val, i.2.1.val, of_decide_eq_true ha', i.2.1.isLt, hCell.2⟩)))
      let u8₁ := u7₁.setReg "v" .real [BLOCK_N, BLOCK_DMODEL] vV
      let u8₂ := u7₂.setReg "v" .real [BLOCK_N, BLOCK_DMODEL] vV
      have hAg8' : u8₁.AgreeOn _ u8₂ := hAg7'.setReg "v" .real [BLOCK_N, BLOCK_DMODEL] vV
      -- Steps 10..11: acc update and e_max := n_e_max
      obtain ⟨vAcc1, hAcca, hAccb, hAg9⟩ := stepStmt_assign_opaque_agree "acc"
        (.add NumericDType.real Broadcast.nil.consSame
          (.mul NumericDType.real .scalarR (.ref .real [BLOCK_DMODEL] "acc") (.ref .real [] "old_scale"))
          (.reduceSum (shape := [BLOCK_N, BLOCK_DMODEL]) ⟨0, by simp⟩ false
            (.mul NumericDType.real Broadcast.nil.consL.consSame
              (.expandDim (shape := [BLOCK_N]) ⟨1, by simp⟩ (.ref .real [BLOCK_N] "p"))
              (.ref .real [BLOCK_N, BLOCK_DMODEL] "v"))))
        hAg8' (evalOp_ex_add
          (evalOp_ex_mul ⟨acc0, by simp [u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hACC]⟩
            ⟨vOS, by simp [u8₁, u7₁, u6₁, u5₁, BlockState.setReg]⟩)
          (evalOp_ex_reduceSum (sh := [BLOCK_N, BLOCK_DMODEL]) ⟨0, by simp⟩ false
            (evalOp_ex_mul (evalOp_ex_expandDim ⟨1, by simp⟩ ⟨vP, by simp [u8₁, u7₁, u6₁, BlockState.setReg]⟩)
              ⟨vV, by simp [u8₁, BlockState.setReg]⟩)))
      let u9₁ := u8₁.setReg "acc" .real [BLOCK_DMODEL] vAcc1
      let u9₂ := u8₂.setReg "acc" .real [BLOCK_DMODEL] vAcc1
      have hAg9' : u9₁.AgreeOn _ u9₂ := hAg9
      obtain ⟨vEM1, hEMa, hEMb, hAg10⟩ := stepStmt_assign_opaque_agree "e_max"
        (.ref .real [] "n_e_max") hAg9' ⟨vNM2, by simp [u9₁, u8₁, u7₁, u6₁, u5₁, u4₁, BlockState.setReg]⟩
      let u10₁ := u9₁.setReg "e_max" .real [] vEM1
      let u10₂ := u9₂.setReg "e_max" .real [] vEM1
      have hAg10' : u10₁.AgreeOn _ u10₂ := hAg10
      have hBody1 : stepStmts (softmaxReduceVLoopBody Logics V Out B_Loc B_Start_Loc B_Seqlen
            max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
            stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index) u0₁ = some u10₁ := by
        dsimp only [softmaxReduceVLoopBody, typedKernel, callSignature,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.drop]
        rw [stepStmts.cons_some hStartN1,
            stepStmts.cons_some (by unfold stepStmt; rw [show evalOp _ u0₁ = some vIdxV from hVIdx1]; rfl),
            stepStmts.cons_some (by unfold stepStmt; rw [show evalOp _ u1₁ = some vQK from hQK1]; rfl),
            stepStmts.cons_some (by exact hNM1a),
            stepStmts.cons_some (by exact hNM2a),
            stepStmts.cons_some (by exact hOSa),
            stepStmts.cons_some (by exact hPa),
            stepStmts.cons_some (by exact hESa),
            stepStmts.cons_some (by unfold stepStmt; rw [show evalOp _ u7₁ = some vV from hV1]; rfl),
            stepStmts.cons_some (by exact hAcca),
            stepStmts.cons_some (by exact hEMa), stepStmts.nil]
      have hBody2 : stepStmts (softmaxReduceVLoopBody Logics V Out B_Loc B_Start_Loc B_Seqlen
            max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
            stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index) u0₂ = some u10₂ := by
        dsimp only [softmaxReduceVLoopBody, typedKernel, callSignature,
          ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
          ComputeDType.eraseDType, Except.bind, bind, List.drop]
        rw [stepStmts.cons_some hStartN2,
            stepStmts.cons_some (by unfold stepStmt; rw [show evalOp _ u0₂ = some vIdxV from hVIdx2]; rfl),
            stepStmts.cons_some (by unfold stepStmt; rw [show evalOp _ u1₂ = some vQK from hQK2]; rfl),
            stepStmts.cons_some (by exact hNM1b),
            stepStmts.cons_some (by exact hNM2b),
            stepStmts.cons_some (by exact hOSb),
            stepStmts.cons_some (by exact hPb),
            stepStmts.cons_some (by exact hESb),
            stepStmts.cons_some (by unfold stepStmt; rw [show evalOp _ u7₂ = some vV from hV2]; rfl),
            stepStmts.cons_some (by exact hAccb),
            stepStmts.cons_some (by exact hEMb), stepStmts.nil]
      rw [hBody1, hBody2]
      have hNextCast : (cur : Int) + (BLOCK_N : Int) = ((cur + BLOCK_N : Nat) : Int) := by omega
      rw [hNextCast]
      obtain ⟨F₁, F₂, esF, accF, hF1, hF2, hmF1, hmF2, hAgF, hCBF, hCHF, hODF, hESF, hACCF⟩ :=
        ih (seqLen - ((cur + BLOCK_N : Nat) : Int)).toNat (by omega) (cur + BLOCK_N) rfl u10₁ u10₂ vEM1 vES1 vAcc1
          hm0 hAg10'
          (by simp [u10₁, u9₁, u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hCB])
          (by simp [u10₁, u9₁, u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hCH])
          (by simp [u10₁, u9₁, u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hSL])
          (by simp [u10₁, u9₁, u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hST])
          (by simp [u10₁, u9₁, u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hON])
          (by simp [u10₁, u9₁, u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hOD])
          (by simp [u10₁, u9₁, u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hOBL])
          (by simp [u10₁, u9₁, u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hVP])
          (by simp [u10₁, BlockState.setReg])
          (by simp [u10₁, u9₁, u8₁, u7₁, BlockState.setReg])
          (by simp [u10₁, u9₁, BlockState.setReg])
      exact ⟨F₁, F₂, esF, accF, hF1, hF2, hmF1, hmF2, hAgF, hCBF, hCHF, hODF, hESF, hACCF⟩
    · have hge : seqLen ≤ (cur : Int) := by omega
      rw [stepForRangeIntAux_ge hBne hge, stepForRangeIntAux_ge hBne hge]
      exact ⟨s₁, s₂, es0, acc0, rfl, rfl, rfl, rfl, hAg, hCB, hCH, hOD, hES, hACC⟩

/-- Row 8 (`softmax_reducev`): every written cell lies in `Out` within `[0, batch * stride_obs)`. -/
theorem softmax_reducev_foot_inBounds
    (Out : RegionName) (stride_obs stride_oh stride_od BLOCK_DMODEL batch heads : Nat)
    (hOd : 0 < stride_od) (hCol : BLOCK_DMODEL * stride_od ≤ stride_oh) (hHead : heads * stride_oh ≤ stride_obs)
    (idx : GridIndex ⟨[batch, heads]⟩) (r : RegionName) (o : Nat)
    (ha : softmaxReduceVOwn Out stride_obs stride_oh stride_od BLOCK_DMODEL (idx.toPids 0) (idx.toPids 1) (r, o)) :
    o < regionAlloc Out (batch * stride_obs) r := by
  rcases ha with ⟨rfl, d, hd, rfl⟩
  have hb : idx.toPids 0 < batch := grid2_pid0_lt idx
  have hh : idx.toPids 1 < heads := grid2_pid1_lt idx
  have hdS : d * stride_od < stride_oh := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hd hOd) hCol
  have hhS : (idx.toPids 1 + 1) * stride_oh ≤ heads * stride_oh := Nat.mul_le_mul_right stride_oh hh
  rw [Nat.add_mul, Nat.one_mul] at hhS
  have hbS : (idx.toPids 0 + 1) * stride_obs ≤ batch * stride_obs := Nat.mul_le_mul_right stride_obs hb
  rw [Nat.add_mul, Nat.one_mul] at hbS
  simp only [regionAlloc, ↓reduceIte]; omega

/-- Whole-grid structural theorem for `softmax_reducev` (`SoftmaxReduceVNegInfChecked.FPValue.typedKernel .fp32`,
which is `SoftmaxReduceVNegInfChecked.FPValue.source`) over any 2D grid `⟨[batch, heads]⟩`. Output footprint
`softmaxReduceVOwn` is static (unmodified `GridStructural`), while `softmaxReduceVRead` is tight and
data-dependent over `B_Seqlen`, `B_Start_Loc`, `B_Loc`, `Logics`, and `V`. -/
theorem softmax_reducev_structural
    (Logics V Out B_Loc B_Start_Loc B_Seqlen : RegionName)
    (max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
      stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N batch heads : Nat)
    (other_kv_index : Int) (hBN : 0 < BLOCK_N)
    (hOd : 0 < stride_od) (hCol : BLOCK_DMODEL * stride_od ≤ stride_oh) (hHead : heads * stride_oh ≤ stride_obs)
    (s : BlockState) :
    GridStructural
      (typedKernel .fp32 Logics V Out B_Loc B_Start_Loc B_Seqlen
        max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
        stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index).toAlgKernel
      ⟨[batch, heads]⟩
      (fun idx => softmaxReduceVOwn Out stride_obs stride_oh stride_od BLOCK_DMODEL (idx.toPids 0) (idx.toPids 1))
      (fun idx => softmaxReduceVRead Logics V B_Loc B_Start_Loc B_Seqlen
        max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
        stride_b_loc_b stride_b_loc_s BLOCK_DMODEL s.mem (idx.toPids 0) (idx.toPids 1))
      (regionAlloc Out (batch * stride_obs))
      s := by
  let k := (typedKernel .fp32 Logics V Out B_Loc B_Start_Loc B_Seqlen
    max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
    stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index).toAlgKernel
  have hLock : ∀ (st₁ st₂ : BlockState),
      st₁.AgreeOn (fun r o => softmaxReduceVRead Logics V B_Loc B_Start_Loc B_Seqlen
        max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
        stride_b_loc_b stride_b_loc_s BLOCK_DMODEL st₁.mem (st₁.pids 0) (st₁.pids 1) (r, o)) st₂ →
      ∃ F₁ F₂,
        exec k st₁ = some F₁ ∧ exec k st₂ = some F₂ ∧
        BlockState.WriteWithin (softmaxReduceVOwn Out stride_obs stride_oh stride_od BLOCK_DMODEL (st₁.pids 0) (st₁.pids 1)) st₁ F₁ ∧
        BlockState.WriteWithin (softmaxReduceVOwn Out stride_obs stride_oh stride_od BLOCK_DMODEL (st₁.pids 0) (st₁.pids 1)) st₂ F₂ ∧
        F₁.AgreeOn (fun r o => softmaxReduceVOwn Out stride_obs stride_oh stride_od BLOCK_DMODEL (st₁.pids 0) (st₁.pids 1) (r, o)) F₂ := by
    intro st₁ st₂ hAg
    let b := st₁.pids 0
    let h := st₁.pids 1
    let seqLen := readIntCell st₁.mem B_Seqlen b
    let startLoc := readIntCell st₁.mem B_Start_Loc b
    let offBLoc : Int := ((b * stride_b_loc_b : Nat) : Int) + ((max_input_len : Int) - seqLen) * (stride_b_loc_s : Int)
    let vPtrsV : Tile .ptr [1, BLOCK_DMODEL] := ⟨fun i => (V, h * stride_vh + i.2.1.val * stride_vd)⟩
    have hSeqEq : readIntCell st₂.mem B_Seqlen b = seqLen := by
      have hm := hAg.mem (Or.inl (Or.inl (Or.inl rfl)))
      simp only [seqLen, readIntCell]; rw [← hm]
    have hStartEq : readIntCell st₂.mem B_Start_Loc b = startLoc := by
      have hm := hAg.mem (Or.inl (Or.inl (Or.inr rfl)))
      simp only [startLoc, readIntCell]; rw [← hm]
    -- First 4 statements (cur_batch, cur_head, load B_Seqlen, load B_Start_Loc)
    have hPre4 : ∀ (bs : BlockState), bs.pids 0 = b → bs.pids 1 = h →
        readIntCell bs.mem B_Seqlen b = seqLen → readIntCell bs.mem B_Start_Loc b = startLoc →
        stepStmts (k.body.take 4) bs =
          some ((((bs.setReg "cur_batch" .nat [] (Tile.scalar b)).setReg "cur_head" .nat [] (Tile.scalar h)).setReg
            "cur_batch_seq_len" .int [] (Tile.scalar seqLen)).setReg "cur_batch_start_loc" .int [] (Tile.scalar startLoc)) := by
      intro bs hpb hph hsq hst
      dsimp only [k, typedKernel, callSignature, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take]
      rw [stepStmts.cons_some (s' := bs.setReg "cur_batch" .nat [] (Tile.scalar b)) (by simp [stepStmt, hpb])]
      rw [stepStmts.cons_some (s' := (bs.setReg "cur_batch" .nat [] (Tile.scalar b)).setReg "cur_head" .nat [] (Tile.scalar h)) (by simp [stepStmt, hph])]
      rw [stepStmts.cons_some (s' := ((bs.setReg "cur_batch" .nat [] (Tile.scalar b)).setReg "cur_head" .nat [] (Tile.scalar h)).setReg "cur_batch_seq_len" .int [] (Tile.scalar seqLen)) (by
        unfold stepStmt
        rw [evalOp_load_region_none_eq (ov := Tile.scalar b) (by simp [BlockState.setReg])]
        simp only [Bind.bind, Option.bind, Option.some.injEq]
        congr 1; apply tile_ext; intro i; cases i; exact hsq)]
      rw [stepStmts.cons_some (s' := (((bs.setReg "cur_batch" .nat [] (Tile.scalar b)).setReg "cur_head" .nat [] (Tile.scalar h)).setReg "cur_batch_seq_len" .int [] (Tile.scalar seqLen)).setReg "cur_batch_start_loc" .int [] (Tile.scalar startLoc)) (by
        unfold stepStmt
        rw [evalOp_load_region_none_eq (ov := Tile.scalar b) (by simp [BlockState.setReg])]
        simp only [Bind.bind, Option.bind, Option.some.injEq]
        congr 1; apply tile_ext; intro i; cases i; exact hst)]
      exact stepStmts.nil
    let s4₁ := (((st₁.setReg "cur_batch" .nat [] (Tile.scalar b)).setReg "cur_head" .nat [] (Tile.scalar h)).setReg
      "cur_batch_seq_len" .int [] (Tile.scalar seqLen)).setReg "cur_batch_start_loc" .int [] (Tile.scalar startLoc)
    let s4₂ := (((st₂.setReg "cur_batch" .nat [] (Tile.scalar b)).setReg "cur_head" .nat [] (Tile.scalar h)).setReg
      "cur_batch_seq_len" .int [] (Tile.scalar seqLen)).setReg "cur_batch_start_loc" .int [] (Tile.scalar startLoc)
    have hP4_1 : stepStmts (k.body.take 4) st₁ = some s4₁ := hPre4 st₁ rfl rfl rfl rfl
    have hP4_2 : stepStmts (k.body.take 4) st₂ = some s4₂ := hPre4 st₂ (by rw [← hAg.pids]) (by rw [← hAg.pids]) hSeqEq hStartEq
    have hAg4 : s4₁.AgreeOn _ s4₂ :=
      (((hAg.setReg "cur_batch" .nat [] (Tile.scalar b)).setReg "cur_head" .nat [] (Tile.scalar h)).setReg
        "cur_batch_seq_len" .int [] (Tile.scalar seqLen)).setReg "cur_batch_start_loc" .int [] (Tile.scalar startLoc)
    -- Next 8 pure statements (offs_n .. acc)
    let offVV : Tile .nat [1, BLOCK_DMODEL] := ⟨fun i => h * stride_vh + i.2.1.val * stride_vd⟩
    let mkMid (bs : BlockState) : BlockState :=
      (((((((bs.setReg "offs_n" .nat [BLOCK_N] (Tile.vec fun i => i.val)).setReg
        "offs_d" .nat [BLOCK_DMODEL] (Tile.vec fun i => i.val)).setReg
        "off_v" .nat [1, BLOCK_DMODEL] offVV).setReg
        "off_b_loc" .int [] (Tile.scalar offBLoc)).setReg
        "v_ptrs" .ptr [1, BLOCK_DMODEL] vPtrsV).setReg
        "e_max" .real [] (Tile.scalar none)).setReg
        "e_sum" .real [] (Tile.scalar (some 0.0))).setReg
        "acc" .real [BLOCK_DMODEL] ⟨fun _ => some 0⟩
    have hMid8 : ∀ (bs : BlockState),
        bs.regs .nat [] "cur_batch" = some (Tile.scalar b) →
        bs.regs .nat [] "cur_head" = some (Tile.scalar h) →
        bs.regs .int [] "cur_batch_seq_len" = some (Tile.scalar seqLen) →
        bs.regs .int [] "cur_batch_start_loc" = some (Tile.scalar startLoc) →
        stepStmts ((k.body.drop 4).take 8) bs = some (mkMid bs) := by
      intro bs hcb hch hsl hst
      dsimp only [k, typedKernel, callSignature, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.drop, List.take, mkMid]
      let m1 := bs.setReg "offs_n" .nat [BLOCK_N] (Tile.vec fun i => i.val)
      let m2 := m1.setReg "offs_d" .nat [BLOCK_DMODEL] (Tile.vec fun i => i.val)
      let m3 := m2.setReg "off_v" .nat [1, BLOCK_DMODEL] offVV
      let m4 := m3.setReg "off_b_loc" .int [] (Tile.scalar offBLoc)
      let m5 := m4.setReg "v_ptrs" .ptr [1, BLOCK_DMODEL] vPtrsV
      let m6 := m5.setReg "e_max" .real [] (Tile.scalar none)
      let m7 := m6.setReg "e_sum" .real [] (Tile.scalar (some 0.0))
      let m8 := m7.setReg "acc" .real [BLOCK_DMODEL] ⟨fun _ => some 0⟩
      rw [stepStmts.cons_some (s' := m1) (by simp [stepStmt, m1])]
      rw [stepStmts.cons_some (s' := m2) (by simp [stepStmt, m2])]
      rw [stepStmts.cons_some (s' := m3) (by
        have hExpD : evalOp (shape := [1, BLOCK_DMODEL]) (.expandDim (shape := [BLOCK_DMODEL]) ⟨0, by simp⟩ (.ref .nat [BLOCK_DMODEL] "offs_d")) m2 =
            some (Tile.expandDim ⟨0, by simp⟩ (Tile.vec fun i => i.val)) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ (.ref .nat [BLOCK_DMODEL] "offs_d") m2 (by simp [m2, BlockState.setReg])
        unfold stepStmt
        simp only [evalOp_add, evalOp_mul, evalOp_constNat, evalOp_ref]
        rw [hExpD]
        simp [m2, m1, BlockState.setReg, hch, m3, offVV, Tile.bop, Tile.expandDim,
          Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.add, NumericDType.mul]; rfl)]
      rw [stepStmts.cons_some (s' := m4) (by
        unfold stepStmt
        simp [evalOp, m3, m2, m1, BlockState.setReg, hcb, hsl, m4, offBLoc, Tile.bop, Broadcast.leftIndex,
          Broadcast.rightIndex, NumericDType.add, NumericDType.sub, NumericDType.mul])]
      rw [stepStmts.cons_some (s' := m5) (by
        unfold stepStmt
        simp [evalOp, m4, m3, BlockState.setReg, m5, vPtrsV, offVV, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex])]
      rw [stepStmts.cons_some (s' := m6) (by simp [stepStmt, m6])]
      rw [stepStmts.cons_some (s' := m7) (by simp [stepStmt, m7])]
      rw [stepStmts.cons_some (s' := m8) (by unfold stepStmt; unfold evalOp; simp [m8])]
      exact stepStmts.nil
    let s12₁ := mkMid s4₁
    let s12₂ := mkMid s4₂
    have hM1 : stepStmts ((k.body.drop 4).take 8) s4₁ = some s12₁ :=
      hMid8 s4₁ (by simp [s4₁, BlockState.setReg]) (by simp [s4₁, BlockState.setReg]) (by simp [s4₁, BlockState.setReg]) (by simp [s4₁, BlockState.setReg])
    have hM2 : stepStmts ((k.body.drop 4).take 8) s4₂ = some s12₂ :=
      hMid8 s4₂ (by simp [s4₂, BlockState.setReg]) (by simp [s4₂, BlockState.setReg]) (by simp [s4₂, BlockState.setReg]) (by simp [s4₂, BlockState.setReg])
    have hAg12 : s12₁.AgreeOn _ s12₂ :=
      (((((((hAg4.setReg "offs_n" .nat [BLOCK_N] (Tile.vec fun i => i.val)).setReg
        "offs_d" .nat [BLOCK_DMODEL] (Tile.vec fun i => i.val)).setReg
        "off_v" .nat [1, BLOCK_DMODEL] offVV).setReg
        "off_b_loc" .int [] (Tile.scalar offBLoc)).setReg
        "v_ptrs" .ptr [1, BLOCK_DMODEL] vPtrsV).setReg
        "e_max" .real [] (Tile.scalar none)).setReg
        "e_sum" .real [] (Tile.scalar (some 0.0))).setReg
        "acc" .real [BLOCK_DMODEL] ⟨fun _ => some 0⟩
    -- Loop execution
    obtain ⟨sL₁, sL₂, esF, accF, hLoop1, hLoop2, hmL1, hmL2, hAgL, hCBL, hCHL, hODL, hESL, hACCL⟩ :=
      softmax_reducev_loop_lockstep Logics V Out B_Loc B_Start_Loc B_Seqlen
        max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
        stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index
        b h hBN st₁.mem seqLen.toNat 0 (by simp [seqLen]) s12₁ s12₂ (Tile.scalar none) (Tile.scalar (some 0.0)) ⟨fun _ => some 0⟩
        (by simp [s12₁, mkMid, s4₁, BlockState.setReg]) hAg12
        (by simp [s12₁, mkMid, s4₁, BlockState.setReg]) (by simp [s12₁, mkMid, s4₁, BlockState.setReg])
        (by simp [s12₁, mkMid, s4₁, BlockState.setReg, seqLen]) (by simp [s12₁, mkMid, s4₁, BlockState.setReg, startLoc])
        (by simp [s12₁, mkMid, BlockState.setReg]) (by simp [s12₁, mkMid, BlockState.setReg])
        (by simp [s12₁, mkMid, BlockState.setReg, offBLoc, seqLen]) (by simp [s12₁, mkMid, BlockState.setReg, vPtrsV])
        (by simp [s12₁, mkMid, BlockState.setReg]) (by simp [s12₁, mkMid, BlockState.setReg])
        (by simp [s12₁, mkMid, BlockState.setReg])
    -- Epilogue (4 statements: acc := acc / e_sum, off_o, out_ptrs, store Out)
    obtain ⟨vAccF, hDiv1, hDiv2, hAgE1⟩ := stepStmt_assign_opaque_agree "acc"
      (.div NumericDType.real .scalarR (.ref .real [BLOCK_DMODEL] "acc") (.ref .real [] "e_sum"))
      hAgL (evalOp_ex_div ⟨accF, by simp [hACCL]⟩ ⟨esF, by simp [hESL]⟩)
    let e1₁ := sL₁.setReg "acc" .real [BLOCK_DMODEL] vAccF
    let e1₂ := sL₂.setReg "acc" .real [BLOCK_DMODEL] vAccF
    have hAgE1' : e1₁.AgreeOn _ e1₂ := hAgE1
    let offOV : Tile .nat [BLOCK_DMODEL] := ⟨fun i => b * stride_obs + h * stride_oh + i.1.val * stride_od⟩
    have hOffO : evalOp (.add NumericDType.nat .scalarL
        (.add NumericDType.nat Broadcast.nil
          (.mul NumericDType.nat Broadcast.nil (.ref .nat [] "cur_batch") (.constNat stride_obs))
          (.mul NumericDType.nat Broadcast.nil (.ref .nat [] "cur_head") (.constNat stride_oh)))
        (.mul NumericDType.nat .scalarR (.ref .nat [BLOCK_DMODEL] "offs_d") (.constNat stride_od))) e1₁ = some offOV := by
      have hcb : e1₁.regs .nat [] "cur_batch" = some (Tile.scalar b) := by simp [e1₁, BlockState.setReg, hCBL]
      have hch : e1₁.regs .nat [] "cur_head" = some (Tile.scalar h) := by simp [e1₁, BlockState.setReg, hCHL]
      have hod : e1₁.regs .nat [BLOCK_DMODEL] "offs_d" = some (Tile.vec fun i => i.val) := by simp [e1₁, BlockState.setReg, hODL]
      unfold evalOp; simp only [evalOp, hcb, hch, hod, Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro i
      simp only [offOV, Tile.bop, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data, NumericDType.add, NumericDType.mul]
    obtain ⟨hOO1, hOO2, hAgE2⟩ := stepStmt_pureAssign_agree "off_o" _ hAgE1' hOffO
    let e2₁ := e1₁.setReg "off_o" .nat [BLOCK_DMODEL] offOV
    let e2₂ := e1₂.setReg "off_o" .nat [BLOCK_DMODEL] offOV
    have hAgE2' : e2₁.AgreeOn _ e2₂ := hAgE2
    let outPtrV : Tile .ptr [BLOCK_DMODEL] := ⟨fun i => (Out, b * stride_obs + h * stride_oh + i.1.val * stride_od)⟩
    have hOutPtr : evalOp (.ptrAdd .scalarL (.ptrBase Out) (.ref .nat [BLOCK_DMODEL] "off_o")) e2₁ = some outPtrV := by
      have hoo : e2₁.regs .nat [BLOCK_DMODEL] "off_o" = some offOV := by simp [e2₁, BlockState.setReg]
      unfold evalOp; simp only [evalOp, hoo, Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro i
      simp only [outPtrV, offOV, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar_data, Nat.zero_add]; rfl
    obtain ⟨hOP1, hOP2, hAgE3⟩ := stepStmt_pureAssign_agree "out_ptrs" _ hAgE2' hOutPtr
    let e3₁ := e2₁.setReg "out_ptrs" .ptr [BLOCK_DMODEL] outPtrV
    let e3₂ := e2₂.setReg "out_ptrs" .ptr [BLOCK_DMODEL] outPtrV
    have hAgE3' : e3₁.AgreeOn _ e3₂ := hAgE3
    have hSt := stepStmt_store_ptr_none_agree (dt := .real) (sh := [BLOCK_DMODEL])
      (ptr := .ref .ptr [BLOCK_DMODEL] "out_ptrs") (val := .ref .real [BLOCK_DMODEL] "acc")
      (pv := outPtrV) (vv := vAccF)
      (own := softmaxReduceVOwn Out stride_obs stride_oh stride_od BLOCK_DMODEL b h) hAgE3'
      (by simp [e3₁, e2₁, e1₁, BlockState.setReg]) (by rw [evalOp_ref, ← hAgE3'.regs]; simp [e3₁, e2₁, e1₁, BlockState.setReg])
      (by simp [e3₁, BlockState.setReg]) (by rw [evalOp_ref, ← hAgE3'.regs]; simp [e3₁, BlockState.setReg])
      (fun i => ⟨rfl, i.1.val, i.1.isLt, rfl⟩)
    obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, _, hAgF⟩ := hSt
    -- Stitch 4 + 8 + 1 + 4 = 17 statements
    have hStitch : ∀ (bs s4 s12 sL F : BlockState),
        stepStmts (k.body.take 4) bs = some s4 →
        stepStmts ((k.body.drop 4).take 8) s4 = some s12 →
        s12.regs .int [] "cur_batch_seq_len" = some (Tile.scalar seqLen) →
        stepForRangeIntAux "start_n" 0 seqLen BLOCK_N
          (softmaxReduceVLoopBody Logics V Out B_Loc B_Start_Loc B_Seqlen
            max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
            stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index) s12 = some sL →
        stepStmt (.assign .real [BLOCK_DMODEL] "acc" (.div NumericDType.real .scalarR (.ref .real [BLOCK_DMODEL] "acc") (.ref .real [] "e_sum"))) sL = some (sL.setReg "acc" .real [BLOCK_DMODEL] vAccF) →
        stepStmt (.assign .nat [BLOCK_DMODEL] "off_o" (.add NumericDType.nat .scalarL (.add NumericDType.nat Broadcast.nil (.mul NumericDType.nat Broadcast.nil (.ref .nat [] "cur_batch") (.constNat stride_obs)) (.mul NumericDType.nat Broadcast.nil (.ref .nat [] "cur_head") (.constNat stride_oh))) (.mul NumericDType.nat .scalarR (.ref .nat [BLOCK_DMODEL] "offs_d") (.constNat stride_od)))) (sL.setReg "acc" .real [BLOCK_DMODEL] vAccF) = some ((sL.setReg "acc" .real [BLOCK_DMODEL] vAccF).setReg "off_o" .nat [BLOCK_DMODEL] offOV) →
        stepStmt (.assign .ptr [BLOCK_DMODEL] "out_ptrs" (.ptrAdd .scalarL (.ptrBase Out) (.ref .nat [BLOCK_DMODEL] "off_o"))) ((sL.setReg "acc" .real [BLOCK_DMODEL] vAccF).setReg "off_o" .nat [BLOCK_DMODEL] offOV) = some (((sL.setReg "acc" .real [BLOCK_DMODEL] vAccF).setReg "off_o" .nat [BLOCK_DMODEL] offOV).setReg "out_ptrs" .ptr [BLOCK_DMODEL] outPtrV) →
        stepStmt (.store .real [BLOCK_DMODEL] (.ptr (.ref .ptr [BLOCK_DMODEL] "out_ptrs")) (.ref .real [BLOCK_DMODEL] "acc") .none) (((sL.setReg "acc" .real [BLOCK_DMODEL] vAccF).setReg "off_o" .nat [BLOCK_DMODEL] offOV).setReg "out_ptrs" .ptr [BLOCK_DMODEL] outPtrV) = some F →
        exec k bs = some F := by
      intro bs s4 s12 sL F hp4 hm8 hsl hlp hd ho hop hst
      have hSp1 : k.body = k.body.take 4 ++ (k.body.drop 4).take 8 ++ k.body.drop 12 := by
        have hd : k.body.drop 12 = (k.body.drop 4).drop 8 := by simp [List.drop_drop]
        rw [hd, List.append_assoc, List.take_append_drop, List.take_append_drop]
      change stepStmts k.body bs = some F
      rw [hSp1, stepStmts.append_some (stepStmts.append_some hp4 ▸ hm8)]
      have hD12 : k.body.drop 12 =
          (.forRangeInt "start_n" (.constInt 0) (.ref .int [] "cur_batch_seq_len") (.constNat BLOCK_N)
            (softmaxReduceVLoopBody Logics V Out B_Loc B_Start_Loc B_Seqlen
              max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
              stride_obs stride_oh stride_od stride_b_loc_b stride_b_loc_s BLOCK_DMODEL BLOCK_N other_kv_index)) ::
          (.assign .real [BLOCK_DMODEL] "acc" (.div NumericDType.real .scalarR (.ref .real [BLOCK_DMODEL] "acc") (.ref .real [] "e_sum"))) ::
          (.assign .nat [BLOCK_DMODEL] "off_o" (.add NumericDType.nat .scalarL (.add NumericDType.nat Broadcast.nil (.mul NumericDType.nat Broadcast.nil (.ref .nat [] "cur_batch") (.constNat stride_obs)) (.mul NumericDType.nat Broadcast.nil (.ref .nat [] "cur_head") (.constNat stride_oh))) (.mul NumericDType.nat .scalarR (.ref .nat [BLOCK_DMODEL] "offs_d") (.constNat stride_od)))) ::
          (.assign .ptr [BLOCK_DMODEL] "out_ptrs" (.ptrAdd .scalarL (.ptrBase Out) (.ref .nat [BLOCK_DMODEL] "off_o"))) ::
          [ .store .real [BLOCK_DMODEL] (.ptr (.ref .ptr [BLOCK_DMODEL] "out_ptrs")) (.ref .real [BLOCK_DMODEL] "acc") .none ] := rfl
      rw [hD12, stepStmts.cons_some (by
        rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := seqLen) (stepV := BLOCK_N) (by simp) (by simp [hsl]) (by simp)]
        exact hlp),
        stepStmts.cons_some (by exact hd), stepStmts.cons_some (by exact ho),
        stepStmts.cons_some (by exact hop), stepStmts.cons_some (by exact hst), stepStmts.nil]
    refine ⟨F₁, F₂,
      hStitch st₁ s4₁ s12₁ sL₁ F₁ hP4_1 hM1 (by simp [s12₁, mkMid, s4₁, BlockState.setReg]) hLoop1 hDiv1 hOO1 hOP1 hSt1,
      hStitch st₂ s4₂ s12₂ sL₂ F₂ hP4_2 hM2 (by simp [s12₂, mkMid, s4₂, BlockState.setReg]) hLoop2 hDiv2 hOO2 hOP2 hSt2,
      fun r o hnot => ?_, fun r o hnot => ?_, agreeOn_mono hAgF fun r o h => ?_⟩
    · have hmE : e3₁.mem = st₁.mem := by simp [e3₁, e2₁, e1₁, BlockState.setReg, hmL1, s12₁, mkMid, s4₁]
      exact (congrFun (congrFun hmE r) o).symm.trans (hW1 r o hnot)
    · have hmE : e3₂.mem = st₂.mem := by simp [e3₂, e2₂, e1₂, BlockState.setReg, hmL2, s12₂, mkMid, s4₂]
      exact (congrFun (congrFun hmE r) o).symm.trans (hW2 r o hnot)
    · rcases h with ⟨hr, d, hd, ho⟩
      exact Or.inr ⟨(⟨d, hd⟩, PUnit.unit), Prod.ext hr.symm ho.symm⟩
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[batch, heads]⟩),
      ProgramStructural k
        (softmaxReduceVOwn Out stride_obs stride_oh stride_od BLOCK_DMODEL (idx.toPids 0) (idx.toPids 1))
        (softmaxReduceVRead Logics V B_Loc B_Start_Loc B_Seqlen
          max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
          stride_b_loc_b stride_b_loc_s BLOCK_DMODEL st.mem (idx.toPids 0) (idx.toPids 1))
        (st.withGridIndex idx) := by
    intro st idx
    obtain ⟨F, _, hE, _, hW, _, _⟩ := hLock (st.withGridIndex idx) (st.withGridIndex idx) (BlockState.AgreeOn.refl _ _)
    refine ⟨F, hE, hW, fun m hAgree => ?_⟩
    have hAg : (st.withGridIndex idx).AgreeOn (fun r o =>
        softmaxReduceVRead Logics V B_Loc B_Start_Loc B_Seqlen
          max_input_len stride_logic_h stride_logic_bs stride_vbs stride_vh stride_vd
          stride_b_loc_b stride_b_loc_s BLOCK_DMODEL st.mem (idx.toPids 0) (idx.toPids 1) (r, o))
        { st.withGridIndex idx with mem := m } :=
      ⟨fun r o h => (hAgree r o h).symm, rfl, rfl, rfl, rfl⟩
    obtain ⟨F₁, F₂, hE1, hE2, _, _, hOut⟩ := hLock (st.withGridIndex idx) { st.withGridIndex idx with mem := m } hAg
    have hEq : F₁ = F := Option.some.inj (hE1.symm.trans hE)
    subst hEq
    exact ⟨F₂, hE2, fun r o hOwn => (hOut.mem hOwn).symm⟩
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (softmax_reducev_foot_inBounds Out stride_obs stride_oh stride_od BLOCK_DMODEL batch heads hOd hCol hHead)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, d1, hd1, ho1⟩; rcases h₂ with ⟨_, d2, hd2, ho2⟩
    obtain ⟨hb, hh, _⟩ := mixed_radix_3_inj_tail hOd hCol hHead
      (grid2_pid1_lt i₁) (grid2_pid1_lt i₂) hd1 hd2 (ho1.symm.trans ho2)
    exact hne (grid2_ext hb hh)

end SoftmaxReduceVRow

/-! ## Section 4: `chunk_cumsum_vector` (`ChunkCumsumVector.Kernels.sourceKernel`) -/

section ChunkCumsumVectorRow
open VeriTile.Bench.Repairs.ChunkCumsumVector
open VeriTile.Bench.Repairs.ChunkCumsumVector.Kernels

private theorem nat_le_cdiv_mul (T BT : Nat) (hBT : 0 < BT) :
    T ≤ (T + BT - 1) / BT * BT := by
  have h1 := Nat.div_add_mod (T + BT - 1) BT
  rw [Nat.mul_comm] at h1
  have h2 := Nat.mod_lt (T + BT - 1) hBT
  omega

/-- Exact `toAlgorithm?` projection for `chunk_cumsum_vector` across all `Call` and `Config` profiles. -/
theorem chunk_cumsum_vector_toAlgorithm_ok (h : Call) (c : Config) :
    (sourceKernel h c).toAlgorithm? = .ok (sourceKernel h c).toAlgKernel := rfl

/-- Per-program owned output footprint of `chunk_cumsum_vector` for block `(i_s, i_bh)`. -/
def chunkCumsumVectorOwn (h : Call) (i_s i_bh : Nat) : WriteFootprint :=
  fun cell =>
    cell.1 = h.output ∧ ∃ t l, t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
      cell.2 = h.outputStrides.address h.H i_bh t (i_s * BS + l)

/-- Tight per-program read domain of `chunk_cumsum_vector` for block `(i_s, i_bh)`. -/
def chunkCumsumVectorRead (h : Call) (i_s i_bh : Nat) : WriteFootprint :=
  fun cell =>
    cell.1 = h.input ∧ ∃ t l, t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
      cell.2 = h.inputStrides.address h.H i_bh t (i_s * BS + l)

private def chunkCumsumVectorLoopBody (h : Call) (c : Config) : List Stmt :=
  match ((sourceKernel h c).toAlgKernel.body.drop 10) with
  | [.forRangeInt _ _ _ _ body] => body
  | _ => []

private theorem chunk_cumsum_vector_loop_lockstep (h : Call) (c : Config)
    (i_s i_bh : Nat) (m_sV : Tile .fp32 [c.BT, c.BT])
    (active_sV : Tile .bool [BS]) (columnsV : Tile .int [BS])
    (hActS : active_sV = ⟨fun j => decide (i_s * BS + j.1.val < h.S)⟩)
    (hColS : columnsV = ⟨fun j => if i_s * BS + j.1.val < h.S then ((i_s * BS + j.1.val : Nat) : Int) else ((i_s * BS : Nat) : Int)⟩) :
    let hi : Nat := (h.T + c.BT - 1) / c.BT
    ∀ (rem : Nat) (cur : Nat), rem = hi - cur → cur ≤ hi →
    ∀ (s₁ s₂ : BlockState) (bzV : Tile .real [BS]),
      s₁.AgreeOn (fun r o => chunkCumsumVectorRead h i_s i_bh (r, o) ∨
        (r = h.output ∧ ∃ t l, t < cur * c.BT ∧ t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
          o = h.outputStrides.address h.H i_bh t (i_s * BS + l))) s₂ →
      s₁.regs .int [] "i_b" = some (Tile.scalar ((i_bh / h.H : Nat) : Int)) →
      s₁.regs .int [] "i_h" = some (Tile.scalar ((i_bh % h.H : Nat) : Int)) →
      s₁.regs .fp32 [c.BT, c.BT] "m_s" = some m_sV →
      s₁.regs .real [BS] "b_z" = some bzV →
      s₁.regs .bool [BS] "active_s" = some active_sV →
      s₁.regs .int [BS] "columns" = some columnsV →
      ∃ F₁ F₂,
        stepForRangeIntAux "i_t" (cur : Int) (hi : Int) 1 (chunkCumsumVectorLoopBody h c) s₁ = some F₁ ∧
        stepForRangeIntAux "i_t" (cur : Int) (hi : Int) 1 (chunkCumsumVectorLoopBody h c) s₂ = some F₂ ∧
        BlockState.WriteWithin (chunkCumsumVectorOwn h i_s i_bh) s₁ F₁ ∧
        BlockState.WriteWithin (chunkCumsumVectorOwn h i_s i_bh) s₂ F₂ ∧
        F₁.AgreeOn (fun r o => chunkCumsumVectorRead h i_s i_bh (r, o) ∨
          (r = h.output ∧ ∃ t l, t < hi * c.BT ∧ t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
            o = h.outputStrides.address h.H i_bh t (i_s * BS + l))) F₂ := by
  intro hi rem
  induction rem with
  | zero =>
    intro cur hrem hle s₁ s₂ _ hAg _ _ _ _ _ _
    have hEq : cur = hi := by omega
    subst hEq
    rw [stepForRangeIntAux_ge Nat.one_ne_zero (Int.le_refl _),
        stepForRangeIntAux_ge Nat.one_ne_zero (Int.le_refl _)]
    exact ⟨s₁, s₂, rfl, rfl, (fun _ _ _ => rfl), (fun _ _ _ => rfl), hAg⟩
  | succ rem ih =>
    intro cur hrem hle s₁ s₂ bzV hAg hIB hIH hMS hBZ hAS hCOL
    have hlt : cur < hi := by omega
    have hltI : (cur : Int) < (hi : Int) := Int.ofNat_lt.mpr hlt
    rw [stepForRangeIntAux_lt Nat.one_ne_zero hltI, stepForRangeIntAux_lt Nat.one_ne_zero hltI]
    let u0₁ := s₁.setReg "i_t" .int [] (Tile.scalar (cur : Int))
    let u0₂ := s₂.setReg "i_t" .int [] (Tile.scalar (cur : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg "i_t" .int [] (Tile.scalar (cur : Int))
    -- 1..7: pure index calculations (start_t, lanes_t, active_t, times, active, p_s, p_z)
    let startTV : Tile .int [] := Tile.scalar ((cur * c.BT : Nat) : Int)
    let lanesTV : Tile .int [c.BT] := ⟨fun j => (j.1.val : Int)⟩
    let activeTV : Tile .bool [c.BT] := ⟨fun j => decide (cur * c.BT + j.1.val < h.T)⟩
    let timesV : Tile .int [c.BT] := ⟨fun j => if cur * c.BT + j.1.val < h.T then ((cur * c.BT + j.1.val : Nat) : Int) else ((cur * c.BT : Nat) : Int)⟩
    let activeV : Tile .bool [c.BT, BS] := ⟨fun j => decide (cur * c.BT + j.1.val < h.T) && decide (i_s * BS + j.2.1.val < h.S)⟩
    let psV : Tile .ptr [c.BT, BS] := ⟨fun j => (h.input,
      (((i_bh / h.H : Nat) : Int) * (h.inputStrides.batch : Int) + ((i_bh % h.H : Nat) : Int) * (h.inputStrides.head : Int) +
        timesV.data (j.1, PUnit.unit) * (h.inputStrides.time : Int) + columnsV.data (j.2.1, PUnit.unit) * (h.inputStrides.channel : Int)).toNat)⟩
    let pzV : Tile .ptr [c.BT, BS] := ⟨fun j => (h.output,
      (((i_bh / h.H : Nat) : Int) * (h.outputStrides.batch : Int) + ((i_bh % h.H : Nat) : Int) * (h.outputStrides.head : Int) +
        timesV.data (j.1, PUnit.unit) * (h.outputStrides.time : Int) + columnsV.data (j.2.1, PUnit.unit) * (h.outputStrides.channel : Int)).toNat)⟩
    let mkPre (bs : BlockState) : BlockState :=
      ((((((bs.setReg "start_t" .int [] startTV).setReg "lanes_t" .int [c.BT] lanesTV).setReg
        "active_t" .bool [c.BT] activeTV).setReg "times" .int [c.BT] timesV).setReg
        "active" .bool [c.BT, BS] activeV).setReg "p_s" .ptr [c.BT, BS] psV).setReg "p_z" .ptr [c.BT, BS] pzV
    have hPre7 : ∀ (bs : BlockState),
        bs.regs .int [] "i_t" = some (Tile.scalar (cur : Int)) →
        bs.regs .int [] "i_b" = some (Tile.scalar ((i_bh / h.H : Nat) : Int)) →
        bs.regs .int [] "i_h" = some (Tile.scalar ((i_bh % h.H : Nat) : Int)) →
        bs.regs .bool [BS] "active_s" = some active_sV →
        bs.regs .int [BS] "columns" = some columnsV →
        stepStmts ((chunkCumsumVectorLoopBody h c).take 7) bs = some (mkPre bs) := by
      intro bs hit hib hih has hcol
      dsimp only [chunkCumsumVectorLoopBody, sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.drop, List.take, mkPre]
      let p1 := bs.setReg "start_t" .int [] startTV
      let p2 := p1.setReg "lanes_t" .int [c.BT] lanesTV
      let p3 := p2.setReg "active_t" .bool [c.BT] activeTV
      let p4 := p3.setReg "times" .int [c.BT] timesV
      let p5 := p4.setReg "active" .bool [c.BT, BS] activeV
      let p6 := p5.setReg "p_s" .ptr [c.BT, BS] psV
      let p7 := p6.setReg "p_z" .ptr [c.BT, BS] pzV
      rw [stepStmts.cons_some (s' := p1) (by
        unfold stepStmt; simp only [evalOp, hit, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (bs.setReg "start_t" .int []); apply tile_ext; intro i; cases i
        simp [startTV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.mul])]
      rw [stepStmts.cons_some (s' := p2) (by
        unfold stepStmt; simp only [evalOp, Bind.bind, Option.bind, Option.some.injEq]; rfl)]
      rw [stepStmts.cons_some (s' := p3) (by
        have hlt2 : p2.regs .int [c.BT] "lanes_t" = some lanesTV := by simp [p2, BlockState.setReg]
        have hst2 : p2.regs .int [] "start_t" = some startTV := by simp [p2, p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hlt2, hst2, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p3]; congr 1; apply tile_ext; intro i
        simp only [activeTV, lanesTV, startTV, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.sub, ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
        change ((i.1.val : Int) < (h.T : Int) - ((cur * c.BT : Nat) : Int)) ↔ (cur * c.BT + i.1.val < h.T)
        omega)]
      rw [stepStmts.cons_some (s' := p4) (by
        have hat3 : p3.regs .bool [c.BT] "active_t" = some activeTV := by simp [p3, BlockState.setReg]
        have hst3 : p3.regs .int [] "start_t" = some startTV := by simp [p3, p2, p1, BlockState.setReg]
        have hlt3 : p3.regs .int [c.BT] "lanes_t" = some lanesTV := by simp [p3, p2, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hat3, hst3, hlt3, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p4]; congr 1; apply tile_ext; intro i
        simp only [timesV, activeTV, lanesTV, startTV, Tile.bop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.add]
        by_cases ha : cur * c.BT + i.1.val < h.T <;> simp [ha])]
      rw [stepStmts.cons_some (s' := p5) (by
        have hE1 : evalOp (shape := [c.BT, 1]) (.expandDim (shape := [c.BT]) ⟨1, by simp⟩ (.ref .bool [c.BT] "active_t")) p4 =
            some (Tile.expandDim ⟨1, by simp⟩ activeTV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p4 (by simp [p4, p3, BlockState.setReg])
        have hE2 : evalOp (shape := [1, BS]) (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .bool [BS] "active_s")) p4 =
            some (Tile.expandDim ⟨0, by simp⟩ active_sV) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ _ p4 (by simp [p4, p3, p2, p1, BlockState.setReg, has])
        unfold stepStmt; simp only [evalOp, hE1, hE2, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p5]; congr 1; apply tile_ext; intro i; rcases i with ⟨i0, i1, ⟨⟩⟩
        simp [activeV, activeTV, hActS, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.dropInsertedIndex]; rfl)]
      rw [stepStmts.cons_some (s' := p6) (by
        have hE1 : evalOp (shape := [c.BT, 1]) (.expandDim (shape := [c.BT]) ⟨1, by simp⟩ (.ref .int [c.BT] "times")) p5 =
            some (Tile.expandDim ⟨1, by simp⟩ timesV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p5 (by simp [p5, p4, BlockState.setReg])
        have hE2 : evalOp (shape := [1, BS]) (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .int [BS] "columns")) p5 =
            some (Tile.expandDim ⟨0, by simp⟩ columnsV) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ _ p5 (by simp [p5, p4, p3, p2, p1, BlockState.setReg, hcol])
        have hib5 : p5.regs .int [] "i_b" = some (Tile.scalar ((i_bh / h.H : Nat) : Int)) := by
          simp [p5, p4, p3, p2, p1, BlockState.setReg, hib]
        have hih5 : p5.regs .int [] "i_h" = some (Tile.scalar ((i_bh % h.H : Nat) : Int)) := by
          simp [p5, p4, p3, p2, p1, BlockState.setReg, hih]
        unfold stepStmt
        simp only [evalOp, hE1, hE2, hib5, hih5, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p6]; congr 1; apply tile_ext; intro i
        simp only [psV, Tile.ptrAdd, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, Nat.zero_add]; rfl)]
      rw [stepStmts.cons_some (s' := p7) (by
        have hE1 : evalOp (shape := [c.BT, 1]) (.expandDim (shape := [c.BT]) ⟨1, by simp⟩ (.ref .int [c.BT] "times")) p6 =
            some (Tile.expandDim ⟨1, by simp⟩ timesV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p6 (by simp [p6, p5, p4, BlockState.setReg])
        have hE2 : evalOp (shape := [1, BS]) (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .int [BS] "columns")) p6 =
            some (Tile.expandDim ⟨0, by simp⟩ columnsV) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ _ p6 (by simp [p6, p5, p4, p3, p2, p1, BlockState.setReg, hcol])
        have hib6 : p6.regs .int [] "i_b" = some (Tile.scalar ((i_bh / h.H : Nat) : Int)) := by
          simp [p6, p5, p4, p3, p2, p1, BlockState.setReg, hib]
        have hih6 : p6.regs .int [] "i_h" = some (Tile.scalar ((i_bh % h.H : Nat) : Int)) := by
          simp [p6, p5, p4, p3, p2, p1, BlockState.setReg, hih]
        unfold stepStmt
        simp only [evalOp, hE1, hE2, hib6, hih6, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p7]; congr 1; apply tile_ext; intro i
        simp only [pzV, Tile.ptrAdd, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, Nat.zero_add]; rfl)]
      exact stepStmts.nil
    let u7₁ := mkPre u0₁
    let u7₂ := mkPre u0₂
    have hP7_1 := hPre7 u0₁ (by simp [u0₁, BlockState.setReg]) (by simp [u0₁, BlockState.setReg, hIB])
      (by simp [u0₁, BlockState.setReg, hIH]) (by simp [u0₁, BlockState.setReg, hAS]) (by simp [u0₁, BlockState.setReg, hCOL])
    have hP7_2 := hPre7 u0₂ (by simp [u0₂, BlockState.setReg]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hIB])
      (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hIH]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hAS])
      (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hCOL])
    have hAg7 : u7₁.AgreeOn _ u7₂ :=
      ((((((hAg0.setReg "start_t" .int [] startTV).setReg "lanes_t" .int [c.BT] lanesTV).setReg
        "active_t" .bool [c.BT] activeTV).setReg "times" .int [c.BT] timesV).setReg
        "active" .bool [c.BT, BS] activeV).setReg "p_s" .ptr [c.BT, BS] psV).setReg "p_z" .ptr [c.BT, BS] pzV
    -- 8: masked load from p_s
    have hPsOff : ∀ j, activeV.data j = true →
        psV.data j = (h.input, h.inputStrides.address h.H i_bh (cur * c.BT + j.1.val) (i_s * BS + j.2.1.val)) := by
      intro j ha
      have ha' : cur * c.BT + j.1.val < h.T ∧ i_s * BS + j.2.1.val < h.S := by
        simpa [activeV, Bool.and_eq_true, decide_eq_true_eq] using ha
      simp only [psV, timesV, hColS, ha'.1, ha'.2, ↓reduceIte, Strides.address, Strides.base]
      congr 1
    have hPzOff : ∀ j, activeV.data j = true →
        pzV.data j = (h.output, h.outputStrides.address h.H i_bh (cur * c.BT + j.1.val) (i_s * BS + j.2.1.val)) := by
      intro j ha
      have ha' : cur * c.BT + j.1.val < h.T ∧ i_s * BS + j.2.1.val < h.S := by
        simpa [activeV, Bool.and_eq_true, decide_eq_true_eq] using ha
      simp only [pzV, timesV, hColS, ha'.1, ha'.2, ↓reduceIte, Strides.address, Strides.base]
      congr 1
    have hOth : ∀ u : BlockState,
        evalOp (.broadcast (.castFloat .real h.inputDType (.const 0)) [c.BT, BS]) u =
          some ⟨fun _ => FloatDType.cast .real h.inputDType (some 0)⟩ := fun u => by
      rw [evalOp_broadcast_local]; unfold evalOp; simp
    obtain ⟨vLd, hLd1, hLd2⟩ := evalOp_load_ptr_maskOther_agree (dt := h.inputDType.toTileDType) (sh := [c.BT, BS])
      (ptr := .ref .ptr [c.BT, BS] "p_s") (m := .ref .bool [c.BT, BS] "active")
      (oth := .broadcast (.castFloat .real h.inputDType (.const 0)) [c.BT, BS]) (pad := .zero)
      (pv := psV) (mv := activeV) (ov := ⟨fun _ => FloatDType.cast .real h.inputDType (some 0)⟩)
      (by simp [u7₁, mkPre, BlockState.setReg]) (by rw [evalOp_ref, ← hAg7.regs]; simp [u7₁, mkPre, BlockState.setReg])
      (by simp [u7₁, mkPre, BlockState.setReg]) (by rw [evalOp_ref, ← hAg7.regs]; simp [u7₁, mkPre, BlockState.setReg])
      (hOth u7₁) (hOth u7₂)
      (fun j ha => by
        have ha' : cur * c.BT + j.1.val < h.T ∧ i_s * BS + j.2.1.val < h.S := by
          simpa [activeV, Bool.and_eq_true, decide_eq_true_eq] using ha
        have hp := hPsOff j ha
        rw [congrArg Prod.fst hp, congrArg Prod.snd hp]
        exact hAg7.mem (Or.inl ⟨rfl, cur * c.BT + j.1.val, j.2.1.val, ha'.1, j.2.1.isLt, ha'.2, rfl⟩))
    let u8₁ := u7₁.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd
    let u8₂ := u7₂.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd
    have hAg8 : u8₁.AgreeOn _ u8₂ := hAg7.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd
    -- 9..10: b_s and b_c (opaque FP dotTyped + add)
    obtain ⟨vBS, hBS1, hBS2, hAg9⟩ := stepStmt_assign_opaque_agree (d := .real) "b_s"
      (.castFloat h.inputDType .real (.ref h.inputDType.toTileDType [c.BT, BS] "__veritile_load_0"))
      hAg8 (evalOp_ex_castFloat (src := h.inputDType) (dst := .real) ⟨vLd, by simp [u8₁, BlockState.setReg]⟩)
    let u9₁ := u8₁.setReg "b_s" .real [c.BT, BS] vBS
    let u9₂ := u8₂.setReg "b_s" .real [c.BT, BS] vBS
    have hAg9' : u9₁.AgreeOn _ u9₂ := hAg9
    let dotOpts : DotOptions :=
      have __src : DotOptions := {}
      { outDType := __src.outDType, allowTF32 := some false, inputPrecision := __src.inputPrecision,
        maxNumImpreciseAcc := __src.maxNumImpreciseAcc }
    obtain ⟨vBC, hBC1, hBC2, hAg10⟩ := stepStmt_assign_opaque_agree (d := .real) "b_c"
      (.add NumericDType.real Broadcast.nil.consSame.consL
        (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .real [BS] "b_z"))
        (.castFloat .fp32 .real (.dotTyped .fp32 .real .fp32 (batch := [])
          (.ref .fp32 [c.BT, c.BT] "m_s") (.ref .real [c.BT, BS] "b_s") dotOpts)))
      hAg9' (evalOp_ex_add
        (evalOp_ex_expandDim ⟨0, by simp⟩ ⟨bzV, by simp [u9₁, u8₁, u7₁, mkPre, u0₁, BlockState.setReg, hBZ]⟩)
        (evalOp_ex_castFloat (src := .fp32) (dst := .real)
          (evalOp_ex_dotTyped (left := .fp32) (right := .real) (out := .fp32) (batch := []) (opts := dotOpts)
            ⟨m_sV, by simp [u9₁, u8₁, u7₁, mkPre, u0₁, BlockState.setReg, hMS]⟩
            ⟨vBS, by simp [u9₁, BlockState.setReg]⟩)))
    let u10₁ := u9₁.setReg "b_c" .real [c.BT, BS] vBC
    let u10₂ := u9₂.setReg "b_c" .real [c.BT, BS] vBC
    have hAg10' : u10₁.AgreeOn _ u10₂ := hAg10
    -- 11: masked store to p_z
    let vOutCast : Tile h.outputDType.toTileDType [c.BT, BS] := ⟨fun j => FloatDType.cast .real h.outputDType (vBC.data j)⟩
    have hVal1 : evalOp (.castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c"))) u10₁ = some vOutCast := by
      unfold evalOp; unfold evalOp; simp [u10₁, BlockState.setReg, vOutCast]
    have hVal2 : evalOp (.castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c"))) u10₂ = some vOutCast :=
      (evalOp_pure_eq _ hAg10' (by solve_safeAt)).symm.trans hVal1
    obtain ⟨u11₁, u11₂, hSt1, hSt2, hW1, hW2, hR11, hAg11⟩ := stepStmt_store_ptr_mask_agree
      (dt := h.outputDType.toTileDType) (sh := [c.BT, BS])
      (ptr := .ref .ptr [c.BT, BS] "p_z")
      (val := .castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c")))
      (m := .ref .bool [c.BT, BS] "active")
      (pv := pzV) (vv := vOutCast) (mv := activeV)
      (own := chunkCumsumVectorOwn h i_s i_bh) hAg10' hVal1 hVal2
      (by simp [u10₁, u9₁, u8₁, u7₁, mkPre, BlockState.setReg])
      (by rw [evalOp_ref, ← hAg10'.regs]; simp [u10₁, u9₁, u8₁, u7₁, mkPre, BlockState.setReg])
      (by simp [u10₁, u9₁, u8₁, u7₁, mkPre, BlockState.setReg])
      (by rw [evalOp_ref, ← hAg10'.regs]; simp [u10₁, u9₁, u8₁, u7₁, mkPre, BlockState.setReg])
      (fun j ha => by
        have ha' : cur * c.BT + j.1.val < h.T ∧ i_s * BS + j.2.1.val < h.S := by
          simpa [activeV, Bool.and_eq_true, decide_eq_true_eq] using ha
        have hp := hPzOff j ha
        exact ⟨congrArg Prod.fst hp, cur * c.BT + j.1.val, j.2.1.val, ha'.1, j.2.1.isLt, ha'.2, congrArg Prod.snd hp⟩)
    -- 12: if i_t >= 0: b_z += sum(b_s, 0)
    have hGe1 : evalOp (.ge ComparableDType.int Broadcast.nil (.ref .int [] "i_t") (.constInt 0)) u11₁ = some (Tile.scalar true) := by
      have hit11 : u11₁.regs .int [] "i_t" = some (Tile.scalar (cur : Int)) := by
        rw [hR11]; simp [u10₁, u9₁, u8₁, u7₁, mkPre, u0₁, BlockState.setReg]
      unfold evalOp; simp [hit11, Tile.cop, ComparableDType.ge]
    have hGe2 : evalOp (.ge ComparableDType.int Broadcast.nil (.ref .int [] "i_t") (.constInt 0)) u11₂ = some (Tile.scalar true) :=
      (evalOp_pure_eq _ hAg11 (by solve_safeAt)).symm.trans hGe1
    obtain ⟨vBZ1, hBZ1, hBZ2, hAg12⟩ := stepStmt_assign_opaque_agree "b_z"
      (.add NumericDType.real Broadcast.nil.consSame (.ref .real [BS] "b_z")
        (.reduceSum (shape := [c.BT, BS]) ⟨0, by simp⟩ false (.ref .real [c.BT, BS] "b_s")))
      hAg11 (evalOp_ex_add
        ⟨bzV, by rw [evalOp_ref, hR11]; simp [u10₁, u9₁, u8₁, u7₁, mkPre, u0₁, BlockState.setReg, hBZ]⟩
        (evalOp_ex_reduceSum (sh := [c.BT, BS]) ⟨0, by simp⟩ false
          ⟨vBS, by rw [evalOp_ref, hR11]; simp [u10₁, u9₁, BlockState.setReg]⟩))
    let u12₁ := u11₁.setReg "b_z" .real [BS] vBZ1
    let u12₂ := u11₂.setReg "b_z" .real [BS] vBZ1
    -- Stitch 7 + 5 statements of loop body
    have hBody : ∀ (u0 u7 u11 : BlockState),
        stepStmts ((chunkCumsumVectorLoopBody h c).take 7) u0 = some u7 →
        evalOp (.load h.inputDType.toTileDType (.ptr (.ref .ptr [c.BT, BS] "p_s"))
          (.maskOther (.ref .bool [c.BT, BS] "active") (.broadcast (.castFloat .real h.inputDType (.const 0)) [c.BT, BS]))) u7 = some vLd →
        stepStmt (.assign .real [c.BT, BS] "b_s" (.castFloat h.inputDType .real (.ref h.inputDType.toTileDType [c.BT, BS] "__veritile_load_0")))
          (u7.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd) =
          some ((u7.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd).setReg "b_s" .real [c.BT, BS] vBS) →
        stepStmt (.assign .real [c.BT, BS] "b_c"
          (.add NumericDType.real Broadcast.nil.consSame.consL
            (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .real [BS] "b_z"))
            (.castFloat .fp32 .real (.dotTyped .fp32 .real .fp32 (batch := [])
              (.ref .fp32 [c.BT, c.BT] "m_s") (.ref .real [c.BT, BS] "b_s") dotOpts))))
          ((u7.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd).setReg "b_s" .real [c.BT, BS] vBS) =
          some (((u7.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd).setReg "b_s" .real [c.BT, BS] vBS).setReg "b_c" .real [c.BT, BS] vBC) →
        stepStmt (.store h.outputDType.toTileDType [c.BT, BS] (.ptr (.ref .ptr [c.BT, BS] "p_z"))
          (.castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c")))
          (.mask (.ref .bool [c.BT, BS] "active")))
          (((u7.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd).setReg "b_s" .real [c.BT, BS] vBS).setReg "b_c" .real [c.BT, BS] vBC) = some u11 →
        evalOp (.ge ComparableDType.int Broadcast.nil (.ref .int [] "i_t") (.constInt 0)) u11 = some (Tile.scalar true) →
        stepStmt (.assign .real [BS] "b_z"
          (.add NumericDType.real Broadcast.nil.consSame (.ref .real [BS] "b_z")
            (.reduceSum (shape := [c.BT, BS]) ⟨0, by simp⟩ false (.ref .real [c.BT, BS] "b_s")))) u11 =
          some (u11.setReg "b_z" .real [BS] vBZ1) →
        stepStmts (chunkCumsumVectorLoopBody h c) u0 = some (u11.setReg "b_z" .real [BS] vBZ1) := by
      intro u0 u7 u11 hp h8 h9 h10 h11 hge h12
      rw [← List.take_append_drop 7 (chunkCumsumVectorLoopBody h c), stepStmts.append_some hp]
      have hD7 : (chunkCumsumVectorLoopBody h c).drop 7 =
          [ .assign h.inputDType.toTileDType [c.BT, BS] "__veritile_load_0"
              (.load h.inputDType.toTileDType (.ptr (.ref .ptr [c.BT, BS] "p_s"))
                (.maskOther (.ref .bool [c.BT, BS] "active") (.broadcast (.castFloat .real h.inputDType (.const 0)) [c.BT, BS]))),
            .assign .real [c.BT, BS] "b_s" (.castFloat h.inputDType .real (.ref h.inputDType.toTileDType [c.BT, BS] "__veritile_load_0")),
            .assign .real [c.BT, BS] "b_c"
              (.add NumericDType.real Broadcast.nil.consSame.consL
                (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .real [BS] "b_z"))
                (.castFloat .fp32 .real (.dotTyped .fp32 .real .fp32 (batch := [])
                  (.ref .fp32 [c.BT, c.BT] "m_s") (.ref .real [c.BT, BS] "b_s") dotOpts))),
            .store h.outputDType.toTileDType [c.BT, BS] (.ptr (.ref .ptr [c.BT, BS] "p_z"))
              (.castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c")))
              (.mask (.ref .bool [c.BT, BS] "active")),
            .ifThen (.ge ComparableDType.int Broadcast.nil (.ref .int [] "i_t") (.constInt 0))
              [.assign .real [BS] "b_z"
                (.add NumericDType.real Broadcast.nil.consSame (.ref .real [BS] "b_z")
                  (.reduceSum (shape := [c.BT, BS]) ⟨0, by simp⟩ false (.ref .real [c.BT, BS] "b_s")))] ] := rfl
      rw [hD7, stepStmts.cons_some (by unfold stepStmt; rw [h8]; rfl),
          stepStmts.cons_some (by exact h9), stepStmts.cons_some (by exact h10),
          stepStmts.cons_some (by exact h11),
          stepStmts.cons_some (by rw [stepStmt_ifThen_eq hge]; simp only [↓reduceIte]; rw [stepStmts.cons_some (by exact h12), stepStmts.nil]),
          stepStmts.nil]
    rw [hBody u0₁ u7₁ u11₁ hP7_1 hLd1 hBS1 hBC1 hSt1 hGe1 hBZ1,
        hBody u0₂ u7₂ u11₂ hP7_2 hLd2 hBS2 hBC2 hSt2 hGe2 hBZ2]
    have hAgNext : u12₁.AgreeOn (fun r o => chunkCumsumVectorRead h i_s i_bh (r, o) ∨
        (r = h.output ∧ ∃ t l, t < (cur + 1) * c.BT ∧ t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
          o = h.outputStrides.address h.H i_bh t (i_s * BS + l))) u12₂ := by
      refine agreeOn_mono hAg12 fun r o ho => ?_
      rcases ho with hRd | ⟨hr, t, l, htCur1, htT, hl, hs, haddr⟩
      · exact Or.inl (Or.inl hRd)
      · by_cases htCur : t < cur * c.BT
        · exact Or.inl (Or.inr ⟨hr, t, l, htCur, htT, hl, hs, haddr⟩)
        · have hjLt : t - cur * c.BT < c.BT := by rw [Nat.add_mul, Nat.one_mul] at htCur1; omega
          refine Or.inr ⟨(⟨t - cur * c.BT, hjLt⟩, ⟨l, hl⟩, PUnit.unit), ?_, ?_⟩
          · simp only [activeV, Bool.and_eq_true, decide_eq_true_eq]
            exact ⟨by omega, hs⟩
          · have ha : activeV.data (⟨t - cur * c.BT, hjLt⟩, ⟨l, hl⟩, PUnit.unit) = true := by
              simp only [activeV, Bool.and_eq_true, decide_eq_true_eq]; exact ⟨by omega, hs⟩
            rw [hPzOff _ ha]
            have hEqT : cur * c.BT + (t - cur * c.BT) = t := by omega
            rw [hEqT, hr, haddr]
    have hNextCast : (cur : Int) + (1 : Nat) = ((cur + 1 : Nat) : Int) := by omega
    rw [hNextCast]
    obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hAgF⟩ := ih (cur + 1) (by omega) (by omega) u12₁ u12₂ vBZ1 hAgNext
      (by simp [u12₁, BlockState.setReg, hR11, u10₁, u9₁, u8₁, u7₁, mkPre, u0₁, hIB])
      (by simp [u12₁, BlockState.setReg, hR11, u10₁, u9₁, u8₁, u7₁, mkPre, u0₁, hIH])
      (by simp [u12₁, BlockState.setReg, hR11, u10₁, u9₁, u8₁, u7₁, mkPre, u0₁, hMS])
      (by simp [u12₁, BlockState.setReg])
      (by simp [u12₁, BlockState.setReg, hR11, u10₁, u9₁, u8₁, u7₁, mkPre, u0₁, hAS])
      (by simp [u12₁, BlockState.setReg, hR11, u10₁, u9₁, u8₁, u7₁, mkPre, u0₁, hCOL])
    refine ⟨F₁, F₂, hF1, hF2, ?_, ?_, hAgF⟩
    · intro r o hnot
      have hm1 : u10₁.mem = s₁.mem := by simp [u10₁, u9₁, u8₁, u7₁, mkPre, u0₁, BlockState.setReg]
      have hm2 : u12₁.mem = u11₁.mem := rfl
      exact (congrFun (congrFun hm1 r) o).symm.trans ((hW1 r o hnot).trans ((congrFun (congrFun hm2 r) o).symm.trans (hWF1 r o hnot)))
    · intro r o hnot
      have hm1 : u10₂.mem = s₂.mem := by simp [u10₂, u9₂, u8₂, u7₂, mkPre, u0₂, BlockState.setReg]
      have hm2 : u12₂.mem = u11₂.mem := rfl
      exact (congrFun (congrFun hm1 r) o).symm.trans ((hW2 r o hnot).trans ((congrFun (congrFun hm2 r) o).symm.trans (hWF2 r o hnot)))

/-- Row 4 (`chunk_cumsum_vector`): every written cell lies in `h.output` within
`[0, h.B * h.outputStrides.batch)`. -/
theorem chunk_cumsum_vector_foot_inBounds (h : Call) (G_s G_bh : Nat)
    (hH : 0 < h.H) (hGbh : G_bh ≤ h.B * h.H)
    (hSC : 0 < h.outputStrides.channel)
    (hST : h.S * h.outputStrides.channel ≤ h.outputStrides.time)
    (hSH : h.T * h.outputStrides.time ≤ h.outputStrides.head)
    (hSB : h.H * h.outputStrides.head ≤ h.outputStrides.batch)
    (idx : GridIndex ⟨[G_s, G_bh]⟩) (r : RegionName) (o : Nat)
    (ha : chunkCumsumVectorOwn h (idx.toPids 0) (idx.toPids 1) (r, o)) :
    o < regionAlloc h.output (h.B * h.outputStrides.batch) r := by
  rcases ha with ⟨rfl, t, l, ht, _, hs, rfl⟩
  simp only [Strides.address, Strides.base, regionAlloc, ↓reduceIte]
  have hBhLt : idx.toPids 1 < h.B * h.H := lt_of_lt_of_le (grid2_pid1_lt idx) hGbh
  have hBLt : idx.toPids 1 / h.H < h.B := (Nat.div_lt_iff_lt_mul hH).2 hBhLt
  have hHLt : idx.toPids 1 % h.H < h.H := Nat.mod_lt _ hH
  have hcS : (idx.toPids 0 * BS + l) * h.outputStrides.channel < h.outputStrides.time :=
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hs hSC) hST
  have htS : (t + 1) * h.outputStrides.time ≤ h.T * h.outputStrides.time := Nat.mul_le_mul_right _ ht
  rw [Nat.add_mul, Nat.one_mul] at htS
  have hhS : (idx.toPids 1 % h.H + 1) * h.outputStrides.head ≤ h.H * h.outputStrides.head := Nat.mul_le_mul_right _ hHLt
  rw [Nat.add_mul, Nat.one_mul] at hhS
  have hbS : (idx.toPids 1 / h.H + 1) * h.outputStrides.batch ≤ h.B * h.outputStrides.batch := Nat.mul_le_mul_right _ hBLt
  rw [Nat.add_mul, Nat.one_mul] at hbS
  omega

/-- Whole-grid structural theorem for `chunk_cumsum_vector` (`ChunkCumsumVector.Kernels.sourceKernel`)
over any 2D grid `⟨[G_s, G_bh]⟩`, with cross-program disjointness and in-bounds writes derived
arithmetically from `h.outputStrides`. -/
theorem chunk_cumsum_vector_structural (h : Call) (c : Config) (G_s G_bh : Nat)
    (hH : 0 < h.H) (hBT : 0 < c.BT) (hGbh : G_bh ≤ h.B * h.H)
    (hSC : 0 < h.outputStrides.channel)
    (hST : h.S * h.outputStrides.channel ≤ h.outputStrides.time)
    (hSH : h.T * h.outputStrides.time ≤ h.outputStrides.head)
    (hSB : h.H * h.outputStrides.head ≤ h.outputStrides.batch)
    (s : BlockState) :
    GridStructural
      (sourceKernel h c).toAlgKernel
      ⟨[G_s, G_bh]⟩
      (fun idx => chunkCumsumVectorOwn h (idx.toPids 0) (idx.toPids 1))
      (fun idx => chunkCumsumVectorRead h (idx.toPids 0) (idx.toPids 1))
      (regionAlloc h.output (h.B * h.outputStrides.batch))
      s := by
  let k := (sourceKernel h c).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G_s, G_bh]⟩),
      ProgramStructural k
        (chunkCumsumVectorOwn h (idx.toPids 0) (idx.toPids 1))
        (chunkCumsumVectorRead h (idx.toPids 0) (idx.toPids 1))
        (st.withGridIndex idx) := by
    intro st idx
    apply ProgramStructural.ofLockstep
    intro st₁ st₂ hAg hpids _ _ _
    let i_s := idx.toPids 0
    let i_bh := idx.toPids 1
    have hp0_1 : st₁.pids 0 = i_s := by rw [hpids]; rfl
    have hp1_1 : st₁.pids 1 = i_bh := by rw [hpids]; rfl
    let active_sV : Tile .bool [BS] := ⟨fun j => decide (i_s * BS + j.1.val < h.S)⟩
    let columnsV : Tile .int [BS] := ⟨fun j => if i_s * BS + j.1.val < h.S then ((i_s * BS + j.1.val : Nat) : Int) else ((i_s * BS : Nat) : Int)⟩
    let m_sV : Tile .fp32 [c.BT, c.BT] := ⟨fun j => if j.1.val ≥ j.2.1.val then FloatDType.fp32.ofReal 1.0 else FloatDType.fp32.ofReal 0.0⟩
    let bz0V : Tile .real [BS] := ⟨fun _ => some 0⟩
    let mkInit (bs : BlockState) : BlockState :=
      ((((((((((bs.setReg "i_s" .int [] (Tile.scalar (i_s : Int))).setReg "i_bh" .int [] (Tile.scalar (i_bh : Int))).setReg
        "i_b" .int [] (Tile.scalar ((i_bh / h.H : Nat) : Int))).setReg
        "i_h" .int [] (Tile.scalar ((i_bh % h.H : Nat) : Int))).setReg
        "o_i" .nat [c.BT] (Tile.vec fun j => j.val)).setReg
        "m_s" .fp32 [c.BT, c.BT] m_sV).setReg
        "b_z" .real [BS] bz0V).setReg
        "start_s" .int [] (Tile.scalar ((i_s * BS : Nat) : Int))).setReg
        "lanes_s" .int [BS] ⟨fun j => (j.1.val : Int)⟩).setReg
        "active_s" .bool [BS] active_sV).setReg
        "columns" .int [BS] columnsV
    have hPre10 : ∀ (bs : BlockState), bs.pids 0 = i_s → bs.pids 1 = i_bh →
        stepStmts (k.body.take 10) bs = some (mkInit bs) := by
      intro bs hp0 hp1
      dsimp only [k, sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take, mkInit]
      let p1 := bs.setReg "i_s" .int [] (Tile.scalar (i_s : Int))
      let p2 := p1.setReg "i_bh" .int [] (Tile.scalar (i_bh : Int))
      let p3 := p2.setReg "i_b" .int [] (Tile.scalar ((i_bh / h.H : Nat) : Int))
      let p4 := p3.setReg "i_h" .int [] (Tile.scalar ((i_bh % h.H : Nat) : Int))
      let p5 := p4.setReg "o_i" .nat [c.BT] (Tile.vec fun j => j.val)
      let p6 := p5.setReg "m_s" .fp32 [c.BT, c.BT] m_sV
      let p7 := p6.setReg "b_z" .real [BS] bz0V
      let p8 := p7.setReg "start_s" .int [] (Tile.scalar ((i_s * BS : Nat) : Int))
      let p9 := p8.setReg "lanes_s" .int [BS] ⟨fun j => (j.1.val : Int)⟩
      let p10 := p9.setReg "active_s" .bool [BS] active_sV
      let p11 := p10.setReg "columns" .int [BS] columnsV
      rw [stepStmts.cons_some (s' := p1) (by simp [stepStmt, evalOp, hp0, p1])]
      rw [stepStmts.cons_some (s' := p2) (by simp [stepStmt, evalOp, hp1, p2, p1])]
      rw [stepStmts.cons_some (s' := p4) (by
        rw [stepStmt_ifThen_eq (b := true) (by simp [evalOp])]
        simp only [↓reduceIte]
        have hReq : ∀ u : BlockState,
            evalOp (.intRequire (.ne ComparableDType.int Broadcast.nil (.castNatToInt (.constNat h.H)) (.constInt 0))
              (.castNatToInt (.constNat h.H))) u = some (Tile.scalar (h.H : Int)) := fun u => by
          unfold evalOp; simp [evalOp, Tile.cop, ComparableDType.ne, Nat.ne_of_gt hH]
        rw [stepStmts.cons_some (s' := p3) (by
          have hibh2 : p2.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) := by simp [p2, BlockState.setReg]
          unfold stepStmt
          simp only [Op.tritonDiv, Op.truncDiv, IntegerExpr.sameShape, evalOp, hReq, hibh2,
            Bind.bind, Option.bind, Option.some.injEq]
          dsimp only [p3]; congr 1; apply tile_ext; intro i; cases i
          simp only [Tile.select, Tile.cop, Tile.bop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
            NumericDType.add, IntegralDType.floorDiv, ComparableDType.lt, Int.add_zero, Int.zero_add,
            not_lt.mpr (Int.natCast_nonneg _), decide_false, Bool.false_eq_true, ↓reduceIte, Int.natCast_ediv])]
        rw [stepStmts.cons_some (s' := p4) (by
          have hibh3 : p3.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) := by simp [p3, p2, BlockState.setReg]
          unfold stepStmt
          simp only [Op.tritonMod, Op.truncMod, Op.truncDiv, IntegerExpr.sameShape, evalOp, hReq, hibh3,
            Bind.bind, Option.bind, Option.some.injEq]
          dsimp only [p4]; congr 1; apply tile_ext; intro i; cases i
          simp only [Tile.select, Tile.cop, Tile.bop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
            NumericDType.add, NumericDType.sub, NumericDType.mul, IntegralDType.floorDiv, ComparableDType.lt,
            Int.add_zero, Int.zero_add, not_lt.mpr (Int.natCast_nonneg _), decide_false,
            Bool.false_eq_true, ↓reduceIte]
          rw [← Int.emod_def, ← Int.natCast_emod])]
        exact stepStmts.nil)]
      rw [stepStmts.cons_some (s' := p5) (by simp [stepStmt, p5])]
      rw [stepStmts.cons_some (s' := p6) (by
        have hE1 : evalOp (shape := [c.BT, 1]) (.expandDim (shape := [c.BT]) ⟨1, by simp⟩ (.ref .nat [c.BT] "o_i")) p5 =
            some (Tile.expandDim ⟨1, by simp⟩ (Tile.vec fun j => j.val)) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p5 (by simp [p5, BlockState.setReg])
        have hE2 : evalOp (shape := [1, c.BT]) (.expandDim (shape := [c.BT]) ⟨0, by simp⟩ (.ref .nat [c.BT] "o_i")) p5 =
            some (Tile.expandDim ⟨0, by simp⟩ (Tile.vec fun j => j.val)) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ _ p5 (by simp [p5, BlockState.setReg])
        have hB1 : evalOp (dtype := .fp32) ((Op.constFloat FloatDType.fp32 1.0).broadcast [c.BT, c.BT]) p5 =
            some ⟨fun _ => FloatDType.fp32.ofReal 1.0⟩ := by unfold evalOp; unfold evalOp; rfl
        have hB0 : evalOp (dtype := .fp32) ((Op.constFloat FloatDType.fp32 0.0).broadcast [c.BT, c.BT]) p5 =
            some ⟨fun _ => FloatDType.fp32.ofReal 0.0⟩ := by unfold evalOp; unfold evalOp; rfl
        unfold stepStmt
        simp only [evalOp, hE1, hE2, hB1, hB0, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p5.setReg "m_s" .fp32 [c.BT, c.BT]); apply tile_ext; intro i; rcases i with ⟨i0, i1, ⟨⟩⟩
        simp only [m_sV, Tile.select, Tile.cop, Tile.expandDim, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex,
          TileShape.dropInsertedIndex, ComparableDType.ge]; by_cases hg : i0.val ≥ i1.val <;> simp [hg])]
      rw [stepStmts.cons_some (s' := p7) (by unfold stepStmt; unfold evalOp; simp [p7, bz0V])]
      rw [stepStmts.cons_some (s' := p8) (by
        have his7 : p7.regs .int [] "i_s" = some (Tile.scalar (i_s : Int)) := by
          simp [p7, p6, p5, p4, p3, p2, p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, his7, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p7.setReg "start_s" .int []); apply tile_ext; intro i; cases i
        simp [Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.mul])]
      rw [stepStmts.cons_some (s' := p9) (by unfold stepStmt; simp [evalOp, p9])]
      rw [stepStmts.cons_some (s' := p10) (by
        have hls9 : p9.regs .int [BS] "lanes_s" = some ⟨fun j => (j.1.val : Int)⟩ := by simp [p9, BlockState.setReg]
        have hss9 : p9.regs .int [] "start_s" = some (Tile.scalar ((i_s * BS : Nat) : Int)) := by simp [p9, p8, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hls9, hss9, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p10]; congr 1; apply tile_ext; intro i
        simp only [active_sV, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.sub, ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
        change ((i.1.val : Int) < (h.S : Int) - ((i_s * BS : Nat) : Int)) ↔ (i_s * BS + i.1.val < h.S)
        omega)]
      rw [stepStmts.cons_some (s' := p11) (by
        have has10 : p10.regs .bool [BS] "active_s" = some active_sV := by simp [p10, BlockState.setReg]
        have hss10 : p10.regs .int [] "start_s" = some (Tile.scalar ((i_s * BS : Nat) : Int)) := by simp [p10, p9, p8, BlockState.setReg]
        have hls10 : p10.regs .int [BS] "lanes_s" = some ⟨fun j => (j.1.val : Int)⟩ := by simp [p10, p9, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, has10, hss10, hls10, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p11]; congr 1; apply tile_ext; intro i
        simp only [columnsV, active_sV, Tile.bop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.add]
        by_cases ha : i_s * BS + i.1.val < h.S <;> simp [ha])]
      exact stepStmts.nil
    let s10₁ := mkInit st₁
    let s10₂ := mkInit st₂
    have hP1 := hPre10 st₁ hp0_1 hp1_1
    have hP2 := hPre10 st₂ (by rw [← hAg.pids]; exact hp0_1) (by rw [← hAg.pids]; exact hp1_1)
    have hAg10 : s10₁.AgreeOn (fun r o => chunkCumsumVectorRead h i_s i_bh (r, o) ∨
        (r = h.output ∧ ∃ t l, t < 0 * c.BT ∧ t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
          o = h.outputStrides.address h.H i_bh t (i_s * BS + l))) s10₂ := by
      have hBase : st₁.AgreeOn (fun r o => chunkCumsumVectorRead h i_s i_bh (r, o) ∨
          (r = h.output ∧ ∃ t l, t < 0 * c.BT ∧ t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
            o = h.outputStrides.address h.H i_bh t (i_s * BS + l))) st₂ := agreeOn_mono hAg fun r o ho => by
        rcases ho with hRd | ⟨_, t, _, ht0, _⟩
        · exact hRd
        · omega
      exact ((((((((((hBase.setReg "i_s" .int [] (Tile.scalar (i_s : Int))).setReg "i_bh" .int [] (Tile.scalar (i_bh : Int))).setReg
        "i_b" .int [] (Tile.scalar ((i_bh / h.H : Nat) : Int))).setReg
        "i_h" .int [] (Tile.scalar ((i_bh % h.H : Nat) : Int))).setReg
        "o_i" .nat [c.BT] (Tile.vec fun j => j.val)).setReg
        "m_s" .fp32 [c.BT, c.BT] m_sV).setReg
        "b_z" .real [BS] bz0V).setReg
        "start_s" .int [] (Tile.scalar ((i_s * BS : Nat) : Int))).setReg
        "lanes_s" .int [BS] ⟨fun j => (j.1.val : Int)⟩).setReg
        "active_s" .bool [BS] active_sV).setReg
        "columns" .int [BS] columnsV
    let hi : Nat := (h.T + c.BT - 1) / c.BT
    obtain ⟨F₁, F₂, hLoop1, hLoop2, hW1, hW2, hAgF⟩ :=
      chunk_cumsum_vector_loop_lockstep h c i_s i_bh m_sV active_sV columnsV rfl rfl
        hi 0 (by simp [hi]) (Nat.zero_le hi) s10₁ s10₂ bz0V hAg10
        (by simp [s10₁, mkInit, BlockState.setReg]) (by simp [s10₁, mkInit, BlockState.setReg])
        (by simp [s10₁, mkInit, BlockState.setReg]) (by simp [s10₁, mkInit, BlockState.setReg])
        (by simp [s10₁, mkInit, BlockState.setReg]) (by simp [s10₁, mkInit, BlockState.setReg])
    have hStitch : ∀ (bs s10 F : BlockState),
        stepStmts (k.body.take 10) bs = some s10 →
        stepForRangeIntAux "i_t" 0 (hi : Int) 1 (chunkCumsumVectorLoopBody h c) s10 = some F →
        exec k bs = some F := by
      intro bs s10 F hp hlp
      change stepStmts k.body bs = some F
      rw [← List.take_append_drop 10 k.body, stepStmts.append_some hp]
      have hD10 : k.body.drop 10 =
          [.forRangeInt "i_t" (.constInt 0)
            (.castNatToInt (.div NumericDType.nat Broadcast.nil
              (.sub NumericDType.nat Broadcast.nil (.add NumericDType.nat Broadcast.nil (.constNat h.T) (.constNat c.BT)) (.constNat 1))
              (.constNat c.BT)))
            (.constNat 1) (chunkCumsumVectorLoopBody h c)] := rfl
      rw [hD10, stepStmts.cons_some (by
        rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (hi : Int)) (stepV := 1) (by simp) (by simp [evalOp, hi, NumericDType.add, NumericDType.sub, NumericDType.div]) (by simp)]
        exact hlp), stepStmts.nil]
    refine ⟨F₁, F₂, hStitch st₁ s10₁ F₁ hP1 hLoop1, hStitch st₂ s10₂ F₂ hP2 hLoop2,
      fun r o hnot => hW1 r o hnot, fun r o hnot => hW2 r o hnot, agreeOn_mono hAgF fun r o ho => ?_⟩
    rcases ho with ⟨hr, t, l, ht, hl, hs, haddr⟩
    exact Or.inr ⟨hr, t, l, Nat.lt_of_lt_of_le ht (nat_le_cdiv_mul h.T c.BT hBT), ht, hl, hs, haddr⟩
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (chunk_cumsum_vector_foot_inBounds h G_s G_bh hH hGbh hSC hST hSH hSB)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, t1, l1, ht1, hl1, hs1, ho1⟩
    rcases h₂ with ⟨_, t2, l2, ht2, hl2, hs2, ho2⟩
    have hEq := ho1.symm.trans ho2
    simp only [Strides.address, Strides.base] at hEq
    obtain ⟨hbDiv, hbMod, _, hCol⟩ := mixed_radix_4_inj_tail hSC hST hSH hSB
      (Nat.mod_lt _ hH) (Nat.mod_lt _ hH) ht1 ht2 hs1 hs2 hEq
    have hbhEq : i₁.toPids 1 = i₂.toPids 1 := by
      have d1 := Nat.div_add_mod (i₁.toPids 1) h.H
      have d2 := Nat.div_add_mod (i₂.toPids 1) h.H
      rw [← d1, ← d2, hbDiv, hbMod]
    have hsEq : i₁.toPids 0 = i₂.toPids 0 := (block_offset_inj hl1 hl2 hCol).1
    exact hne (grid2_ext hsEq hbhEq)

end ChunkCumsumVectorRow

/-! ## Section 6: `reversed_cumsum` (`ReversedCumsum.Kernels.sourceKernel`) -/

section ReversedCumsumRow
open VeriTile.Bench.Repairs.ReversedCumsum
open VeriTile.Bench.Repairs.ReversedCumsum.Kernels

private theorem nat_le_cdiv_mul' (T BT : Nat) (hBT : 0 < BT) :
    T ≤ (T + BT - 1) / BT * BT := by
  have h1 := Nat.div_add_mod (T + BT - 1) BT
  rw [Nat.mul_comm] at h1
  have h2 := Nat.mod_lt (T + BT - 1) hBT
  omega

/-- Exact `toAlgorithm?` projection for `reversed_cumsum` across all `Call` and `Config` profiles. -/
theorem reversed_cumsum_toAlgorithm_ok (h : Call) (c : Config) :
    (sourceKernel h c).toAlgorithm? = .ok (sourceKernel h c).toAlgKernel := rfl

/-- Per-program owned output footprint of `reversed_cumsum` for block `(i_s, i_bh)`. -/
def reversedCumsumOwn (h : Call) (i_s i_bh : Nat) : WriteFootprint :=
  fun cell =>
    cell.1 = h.output ∧ ∃ t l, t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
      cell.2 = i_bh * (h.T * h.S) + t * h.S + (i_s * BS + l)

/-- Tight per-program read domain of `reversed_cumsum` for block `(i_s, i_bh)`. -/
def reversedCumsumRead (h : Call) (i_s i_bh : Nat) : WriteFootprint :=
  fun cell =>
    cell.1 = h.input ∧ ∃ t l, t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
      cell.2 = i_bh * (h.T * h.S) + t * h.S + (i_s * BS + l)

private def reversedCumsumLoopBody (h : Call) (c : Config) : List Stmt :=
  match ((sourceKernel h c).toAlgKernel.body.drop 4) with
  | [.forRangeInt _ _ _ _ body] => body
  | _ => []

private theorem reversed_cumsum_loop_lockstep (h : Call) (c : Config)
    (i_s i_bh : Nat) (m_sV : Tile .fp32 [c.BT, c.BT]) :
    ∀ (rem : Nat) (cur : Int), rem = (1 - cur).toNat → cur ≤ 1 →
    ∀ (s₁ s₂ : BlockState) (bzV : Tile .real [BS]),
      s₁.AgreeOn (fun r o => reversedCumsumRead h i_s i_bh (r, o) ∨
        (r = h.output ∧ ∃ t l, (1 - cur).toNat * c.BT ≤ t ∧ t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
          o = i_bh * (h.T * h.S) + t * h.S + (i_s * BS + l))) s₂ →
      s₁.regs .int [] "i_s" = some (Tile.scalar (i_s : Int)) →
      s₁.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) →
      s₁.regs .fp32 [c.BT, c.BT] "m_s" = some m_sV →
      s₁.regs .real [BS] "b_z" = some bzV →
      ∃ F₁ F₂,
        stepForRangeIntAux "__rev_i_t" cur 1 1 (reversedCumsumLoopBody h c) s₁ = some F₁ ∧
        stepForRangeIntAux "__rev_i_t" cur 1 1 (reversedCumsumLoopBody h c) s₂ = some F₂ ∧
        BlockState.WriteWithin (reversedCumsumOwn h i_s i_bh) s₁ F₁ ∧
        BlockState.WriteWithin (reversedCumsumOwn h i_s i_bh) s₂ F₂ ∧
        F₁.AgreeOn (fun r o => reversedCumsumRead h i_s i_bh (r, o) ∨
          reversedCumsumOwn h i_s i_bh (r, o)) F₂ := by
  intro rem
  induction rem with
  | zero =>
    intro cur hrem hle s₁ s₂ _ hAg _ _ _ _
    have hEq : cur = 1 := by omega
    subst hEq
    rw [stepForRangeIntAux_ge Nat.one_ne_zero (Int.le_refl _),
        stepForRangeIntAux_ge Nat.one_ne_zero (Int.le_refl _)]
    refine ⟨s₁, s₂, rfl, rfl, (fun _ _ _ => rfl), (fun _ _ _ => rfl),
      agreeOn_mono hAg fun r o ho => ?_⟩
    rcases ho with hRd | ⟨hr, t, l, ht, hl, hs, haddr⟩
    · exact Or.inl hRd
    · exact Or.inr ⟨hr, t, l, by simp, ht, hl, hs, haddr⟩
  | succ rem ih =>
    intro cur hrem hle s₁ s₂ bzV hAg hIS hIBH hMS hBZ
    have hlt : cur < 1 := by omega
    let kNat : Nat := (-cur).toNat
    have hCurEq : cur = -(kNat : Int) := by omega
    rw [stepForRangeIntAux_lt Nat.one_ne_zero hlt, stepForRangeIntAux_lt Nat.one_ne_zero hlt]
    let u0₁ := s₁.setReg "__rev_i_t" .int [] (Tile.scalar cur)
    let u0₂ := s₂.setReg "__rev_i_t" .int [] (Tile.scalar cur)
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg "__rev_i_t" .int [] (Tile.scalar cur)
    let activeTV : Tile .bool [c.BT] := ⟨fun j => decide (kNat * c.BT + j.1.val < h.T)⟩
    let activeSV : Tile .bool [BS] := ⟨fun j => decide (i_s * BS + j.1.val < h.S)⟩
    let timesV : Tile .int [c.BT] := ⟨fun j => if kNat * c.BT + j.1.val < h.T then ((kNat * c.BT + j.1.val : Nat) : Int) else ((kNat * c.BT : Nat) : Int)⟩
    let featV : Tile .int [BS] := ⟨fun j => if i_s * BS + j.1.val < h.S then ((i_s * BS + j.1.val : Nat) : Int) else ((i_s * BS : Nat) : Int)⟩
    let activeV : Tile .bool [c.BT, BS] := ⟨fun j => decide (kNat * c.BT + j.1.val < h.T) && decide (i_s * BS + j.2.1.val < h.S)⟩
    let psV : Tile .ptr [c.BT, BS] := ⟨fun j => (h.input,
      ((i_bh : Int) * ((h.T * h.S : Nat) : Int) + timesV.data (j.1, PUnit.unit) * (h.S : Int) + featV.data (j.2.1, PUnit.unit) * (1 : Int)).toNat)⟩
    let pzV : Tile .ptr [c.BT, BS] := ⟨fun j => (h.output,
      ((i_bh : Int) * ((h.T * h.S : Nat) : Int) + timesV.data (j.1, PUnit.unit) * (h.S : Int) + featV.data (j.2.1, PUnit.unit) * (1 : Int)).toNat)⟩
    let mkPre (bs : BlockState) : BlockState :=
      (((((((((((bs.setReg "i_t" .int [] (Tile.scalar (kNat : Int))).setReg
        "start_t" .int [] (Tile.scalar ((kNat * c.BT : Nat) : Int))).setReg
        "start_s" .int [] (Tile.scalar ((i_s * BS : Nat) : Int))).setReg
        "lane_t" .int [c.BT] ⟨fun j => (j.1.val : Int)⟩).setReg
        "lane_s" .int [BS] ⟨fun j => (j.1.val : Int)⟩).setReg
        "active_t" .bool [c.BT] activeTV).setReg
        "active_s" .bool [BS] activeSV).setReg
        "times" .int [c.BT] timesV).setReg
        "features" .int [BS] featV).setReg
        "active" .bool [c.BT, BS] activeV).setReg
        "p_s" .ptr [c.BT, BS] psV).setReg
        "p_z" .ptr [c.BT, BS] pzV
    have hPre12 : ∀ (bs : BlockState),
        bs.regs .int [] "__rev_i_t" = some (Tile.scalar cur) →
        bs.regs .int [] "i_s" = some (Tile.scalar (i_s : Int)) →
        bs.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) →
        stepStmts ((reversedCumsumLoopBody h c).take 12) bs = some (mkPre bs) := by
      intro bs hrev his hibh
      dsimp only [reversedCumsumLoopBody, sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.drop, List.take, mkPre]
      let p1 := bs.setReg "i_t" .int [] (Tile.scalar (kNat : Int))
      let p2 := p1.setReg "start_t" .int [] (Tile.scalar ((kNat * c.BT : Nat) : Int))
      let p3 := p2.setReg "start_s" .int [] (Tile.scalar ((i_s * BS : Nat) : Int))
      let p4 := p3.setReg "lane_t" .int [c.BT] ⟨fun j => (j.1.val : Int)⟩
      let p5 := p4.setReg "lane_s" .int [BS] ⟨fun j => (j.1.val : Int)⟩
      let p6 := p5.setReg "active_t" .bool [c.BT] activeTV
      let p7 := p6.setReg "active_s" .bool [BS] activeSV
      let p8 := p7.setReg "times" .int [c.BT] timesV
      let p9 := p8.setReg "features" .int [BS] featV
      let p10 := p9.setReg "active" .bool [c.BT, BS] activeV
      let p11 := p10.setReg "p_s" .ptr [c.BT, BS] psV
      let p12 := p11.setReg "p_z" .ptr [c.BT, BS] pzV
      rw [stepStmts.cons_some (s' := p1) (by
        unfold stepStmt; simp only [evalOp, hrev, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p1]; congr 1; apply tile_ext; intro i; cases i
        simp [Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.sub, hCurEq])]
      rw [stepStmts.cons_some (s' := p2) (by
        have hit1 : p1.regs .int [] "i_t" = some (Tile.scalar (kNat : Int)) := by simp [p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hit1, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p1.setReg "start_t" .int []); apply tile_ext; intro i; cases i
        simp [Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.mul])]
      rw [stepStmts.cons_some (s' := p3) (by
        have his2 : p2.regs .int [] "i_s" = some (Tile.scalar (i_s : Int)) := by simp [p2, p1, BlockState.setReg, his]
        unfold stepStmt; simp only [evalOp, his2, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p2.setReg "start_s" .int []); apply tile_ext; intro i; cases i
        simp [Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.mul])]
      rw [stepStmts.cons_some (s' := p4) (by unfold stepStmt; simp [evalOp, p4])]
      rw [stepStmts.cons_some (s' := p5) (by unfold stepStmt; simp [evalOp, p5])]
      rw [stepStmts.cons_some (s' := p6) (by
        have hlt5 : p5.regs .int [c.BT] "lane_t" = some ⟨fun j => (j.1.val : Int)⟩ := by simp [p5, p4, BlockState.setReg]
        have hst5 : p5.regs .int [] "start_t" = some (Tile.scalar ((kNat * c.BT : Nat) : Int)) := by simp [p5, p4, p3, p2, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hlt5, hst5, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p6]; congr 1; apply tile_ext; intro i
        simp only [activeTV, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.sub, ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
        change ((i.1.val : Int) < (h.T : Int) - ((kNat * c.BT : Nat) : Int)) ↔ (kNat * c.BT + i.1.val < h.T)
        omega)]
      rw [stepStmts.cons_some (s' := p7) (by
        have hls6 : p6.regs .int [BS] "lane_s" = some ⟨fun j => (j.1.val : Int)⟩ := by simp [p6, p5, BlockState.setReg]
        have hss6 : p6.regs .int [] "start_s" = some (Tile.scalar ((i_s * BS : Nat) : Int)) := by simp [p6, p5, p4, p3, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hls6, hss6, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p7]; congr 1; apply tile_ext; intro i
        simp only [activeSV, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.sub, ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
        change ((i.1.val : Int) < (h.S : Int) - ((i_s * BS : Nat) : Int)) ↔ (i_s * BS + i.1.val < h.S)
        omega)]
      rw [stepStmts.cons_some (s' := p8) (by
        have hat7 : p7.regs .bool [c.BT] "active_t" = some activeTV := by simp [p7, p6, BlockState.setReg]
        have hst7 : p7.regs .int [] "start_t" = some (Tile.scalar ((kNat * c.BT : Nat) : Int)) := by simp [p7, p6, p5, p4, p3, p2, BlockState.setReg]
        have hlt7 : p7.regs .int [c.BT] "lane_t" = some ⟨fun j => (j.1.val : Int)⟩ := by simp [p7, p6, p5, p4, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hat7, hst7, hlt7, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p8]; congr 1; apply tile_ext; intro i
        simp only [timesV, activeTV, Tile.bop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.add]
        by_cases ha : kNat * c.BT + i.1.val < h.T <;> simp [ha])]
      rw [stepStmts.cons_some (s' := p9) (by
        have has8 : p8.regs .bool [BS] "active_s" = some activeSV := by simp [p8, p7, BlockState.setReg]
        have hss8 : p8.regs .int [] "start_s" = some (Tile.scalar ((i_s * BS : Nat) : Int)) := by simp [p8, p7, p6, p5, p4, p3, BlockState.setReg]
        have hls8 : p8.regs .int [BS] "lane_s" = some ⟨fun j => (j.1.val : Int)⟩ := by simp [p8, p7, p6, p5, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, has8, hss8, hls8, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p9]; congr 1; apply tile_ext; intro i
        simp only [featV, activeSV, Tile.bop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.add]
        by_cases ha : i_s * BS + i.1.val < h.S <;> simp [ha])]
      rw [stepStmts.cons_some (s' := p10) (by
        have hE1 : evalOp (shape := [c.BT, 1]) (.expandDim (shape := [c.BT]) ⟨1, by simp⟩ (.ref .bool [c.BT] "active_t")) p9 =
            some (Tile.expandDim ⟨1, by simp⟩ activeTV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p9 (by simp [p9, p8, p7, p6, BlockState.setReg])
        have hE2 : evalOp (shape := [1, BS]) (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .bool [BS] "active_s")) p9 =
            some (Tile.expandDim ⟨0, by simp⟩ activeSV) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ _ p9 (by simp [p9, p8, p7, BlockState.setReg])
        unfold stepStmt; simp only [evalOp, hE1, hE2, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p9.setReg "active" .bool [c.BT, BS]); apply tile_ext; intro i; rcases i with ⟨i0, i1, ⟨⟩⟩
        simp [activeV, activeTV, activeSV, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.dropInsertedIndex]; rfl)]
      rw [stepStmts.cons_some (s' := p11) (by
        have hE1 : evalOp (shape := [c.BT, 1]) (.expandDim (shape := [c.BT]) ⟨1, by simp⟩ (.ref .int [c.BT] "times")) p10 =
            some (Tile.expandDim ⟨1, by simp⟩ timesV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p10 (by simp [p10, p9, p8, BlockState.setReg])
        have hE2 : evalOp (shape := [1, BS]) (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .int [BS] "features")) p10 =
            some (Tile.expandDim ⟨0, by simp⟩ featV) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ _ p10 (by simp [p10, p9, BlockState.setReg])
        have hibh10 : p10.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) := by
          simp [p10, p9, p8, p7, p6, p5, p4, p3, p2, p1, BlockState.setReg, hibh]
        unfold stepStmt
        simp only [evalOp, hE1, hE2, hibh10, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p11]; congr 1; apply tile_ext; intro i
        simp only [psV, Tile.ptrAdd, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, Nat.zero_add]; rfl)]
      rw [stepStmts.cons_some (s' := p12) (by
        have hE1 : evalOp (shape := [c.BT, 1]) (.expandDim (shape := [c.BT]) ⟨1, by simp⟩ (.ref .int [c.BT] "times")) p11 =
            some (Tile.expandDim ⟨1, by simp⟩ timesV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p11 (by simp [p11, p10, p9, p8, BlockState.setReg])
        have hE2 : evalOp (shape := [1, BS]) (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .int [BS] "features")) p11 =
            some (Tile.expandDim ⟨0, by simp⟩ featV) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ _ p11 (by simp [p11, p10, p9, BlockState.setReg])
        have hibh11 : p11.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) := by
          simp [p11, p10, p9, p8, p7, p6, p5, p4, p3, p2, p1, BlockState.setReg, hibh]
        unfold stepStmt
        simp only [evalOp, hE1, hE2, hibh11, Bind.bind, Option.bind, Option.some.injEq]
        dsimp only [p12]; congr 1; apply tile_ext; intro i
        simp only [pzV, Tile.ptrAdd, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar_data, NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, Nat.zero_add]; rfl)]
      exact stepStmts.nil
    let u12₁ := mkPre u0₁
    let u12₂ := mkPre u0₂
    have hP12_1 := hPre12 u0₁ (by simp [u0₁, BlockState.setReg]) (by simp [u0₁, BlockState.setReg, hIS])
      (by simp [u0₁, BlockState.setReg, hIBH])
    have hP12_2 := hPre12 u0₂ (by simp [u0₂, BlockState.setReg])
      (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hIS])
      (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hIBH])
    have hAg12 : u12₁.AgreeOn _ u12₂ :=
      (((((((((((hAg0.setReg "i_t" .int [] (Tile.scalar (kNat : Int))).setReg
        "start_t" .int [] (Tile.scalar ((kNat * c.BT : Nat) : Int))).setReg
        "start_s" .int [] (Tile.scalar ((i_s * BS : Nat) : Int))).setReg
        "lane_t" .int [c.BT] ⟨fun j => (j.1.val : Int)⟩).setReg
        "lane_s" .int [BS] ⟨fun j => (j.1.val : Int)⟩).setReg
        "active_t" .bool [c.BT] activeTV).setReg
        "active_s" .bool [BS] activeSV).setReg
        "times" .int [c.BT] timesV).setReg
        "features" .int [BS] featV).setReg
        "active" .bool [c.BT, BS] activeV).setReg
        "p_s" .ptr [c.BT, BS] psV).setReg
        "p_z" .ptr [c.BT, BS] pzV
    have hPsOff : ∀ j, activeV.data j = true →
        psV.data j = (h.input, i_bh * (h.T * h.S) + (kNat * c.BT + j.1.val) * h.S + (i_s * BS + j.2.1.val)) := by
      intro j ha
      have ha' : kNat * c.BT + j.1.val < h.T ∧ i_s * BS + j.2.1.val < h.S := by
        simpa [activeV, Bool.and_eq_true, decide_eq_true_eq] using ha
      simp only [psV, timesV, featV, ha'.1, ha'.2, ↓reduceIte, Int.mul_one]
      congr 1
    have hPzOff : ∀ j, activeV.data j = true →
        pzV.data j = (h.output, i_bh * (h.T * h.S) + (kNat * c.BT + j.1.val) * h.S + (i_s * BS + j.2.1.val)) := by
      intro j ha
      have ha' : kNat * c.BT + j.1.val < h.T ∧ i_s * BS + j.2.1.val < h.S := by
        simpa [activeV, Bool.and_eq_true, decide_eq_true_eq] using ha
      simp only [pzV, timesV, featV, ha'.1, ha'.2, ↓reduceIte, Int.mul_one]
      congr 1
    have hOth : ∀ u : BlockState,
        evalOp (.broadcast (.castFloat .real h.inputDType (.const 0)) [c.BT, BS]) u =
          some ⟨fun _ => FloatDType.cast .real h.inputDType (some 0)⟩ := fun u => by
      rw [evalOp_broadcast_local]; unfold evalOp; simp
    obtain ⟨vLd, hLd1, hLd2⟩ := evalOp_load_ptr_maskOther_agree (dt := h.inputDType.toTileDType) (sh := [c.BT, BS])
      (ptr := .ref .ptr [c.BT, BS] "p_s") (m := .ref .bool [c.BT, BS] "active")
      (oth := .broadcast (.castFloat .real h.inputDType (.const 0)) [c.BT, BS]) (pad := .zero)
      (pv := psV) (mv := activeV) (ov := ⟨fun _ => FloatDType.cast .real h.inputDType (some 0)⟩)
      (by simp [u12₁, mkPre, BlockState.setReg]) (by rw [evalOp_ref, ← hAg12.regs]; simp [u12₁, mkPre, BlockState.setReg])
      (by simp [u12₁, mkPre, BlockState.setReg]) (by rw [evalOp_ref, ← hAg12.regs]; simp [u12₁, mkPre, BlockState.setReg])
      (hOth u12₁) (hOth u12₂)
      (fun j ha => by
        have ha' : kNat * c.BT + j.1.val < h.T ∧ i_s * BS + j.2.1.val < h.S := by
          simpa [activeV, Bool.and_eq_true, decide_eq_true_eq] using ha
        have hp := hPsOff j ha
        rw [congrArg Prod.fst hp, congrArg Prod.snd hp]
        exact hAg12.mem (Or.inl ⟨rfl, kNat * c.BT + j.1.val, j.2.1.val, ha'.1, j.2.1.isLt, ha'.2, rfl⟩))
    let u13₁ := u12₁.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd
    let u13₂ := u12₂.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd
    have hAg13 : u13₁.AgreeOn _ u13₂ := hAg12.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd
    obtain ⟨vBS, hBS1, hBS2, hAg14⟩ := stepStmt_assign_opaque_agree (d := .real) "b_s"
      (.castFloat h.inputDType .real (.ref h.inputDType.toTileDType [c.BT, BS] "__veritile_load_0"))
      hAg13 (evalOp_ex_castFloat (src := h.inputDType) (dst := .real) ⟨vLd, by simp [u13₁, BlockState.setReg]⟩)
    let u14₁ := u13₁.setReg "b_s" .real [c.BT, BS] vBS
    let u14₂ := u13₂.setReg "b_s" .real [c.BT, BS] vBS
    have hAg14' : u14₁.AgreeOn _ u14₂ := hAg14
    let dotOpts : DotOptions :=
      have __src : DotOptions := {}
      { outDType := __src.outDType, allowTF32 := some false, inputPrecision := __src.inputPrecision,
        maxNumImpreciseAcc := __src.maxNumImpreciseAcc }
    obtain ⟨vBC, hBC1, hBC2, hAg15⟩ := stepStmt_assign_opaque_agree (d := .real) "b_c"
      (.add NumericDType.real Broadcast.nil.consSame.consL
        (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .real [BS] "b_z"))
        (.castFloat .fp32 .real (.dotTyped .fp32 .real .fp32 (batch := [])
          (.ref .fp32 [c.BT, c.BT] "m_s") (.ref .real [c.BT, BS] "b_s") dotOpts)))
      hAg14' (evalOp_ex_add
        (evalOp_ex_expandDim ⟨0, by simp⟩ ⟨bzV, by simp [u14₁, u13₁, u12₁, mkPre, u0₁, BlockState.setReg, hBZ]⟩)
        (evalOp_ex_castFloat (src := .fp32) (dst := .real)
          (evalOp_ex_dotTyped (left := .fp32) (right := .real) (out := .fp32) (batch := []) (opts := dotOpts)
            ⟨m_sV, by simp [u14₁, u13₁, u12₁, mkPre, u0₁, BlockState.setReg, hMS]⟩
            ⟨vBS, by simp [u14₁, BlockState.setReg]⟩)))
    let u15₁ := u14₁.setReg "b_c" .real [c.BT, BS] vBC
    let u15₂ := u14₂.setReg "b_c" .real [c.BT, BS] vBC
    have hAg15' : u15₁.AgreeOn _ u15₂ := hAg15
    let vOutCast : Tile h.outputDType.toTileDType [c.BT, BS] := ⟨fun j => FloatDType.cast .real h.outputDType (vBC.data j)⟩
    have hVal1 : evalOp (.castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c"))) u15₁ = some vOutCast := by
      unfold evalOp; unfold evalOp; simp [u15₁, BlockState.setReg, vOutCast]
    have hVal2 : evalOp (.castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c"))) u15₂ = some vOutCast :=
      (evalOp_pure_eq _ hAg15' (by solve_safeAt)).symm.trans hVal1
    obtain ⟨u16₁, u16₂, hSt1, hSt2, hW1, hW2, hR16, hAg16⟩ := stepStmt_store_ptr_mask_agree
      (dt := h.outputDType.toTileDType) (sh := [c.BT, BS])
      (ptr := .ref .ptr [c.BT, BS] "p_z")
      (val := .castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c")))
      (m := .ref .bool [c.BT, BS] "active")
      (pv := pzV) (vv := vOutCast) (mv := activeV)
      (own := reversedCumsumOwn h i_s i_bh) hAg15' hVal1 hVal2
      (by simp [u15₁, u14₁, u13₁, u12₁, mkPre, BlockState.setReg])
      (by rw [evalOp_ref, ← hAg15'.regs]; simp [u15₁, u14₁, u13₁, u12₁, mkPre, BlockState.setReg])
      (by simp [u15₁, u14₁, u13₁, u12₁, mkPre, BlockState.setReg])
      (by rw [evalOp_ref, ← hAg15'.regs]; simp [u15₁, u14₁, u13₁, u12₁, mkPre, BlockState.setReg])
      (fun j ha => by
        have ha' : kNat * c.BT + j.1.val < h.T ∧ i_s * BS + j.2.1.val < h.S := by
          simpa [activeV, Bool.and_eq_true, decide_eq_true_eq] using ha
        have hp := hPzOff j ha
        exact ⟨congrArg Prod.fst hp, kNat * c.BT + j.1.val, j.2.1.val, ha'.1, j.2.1.isLt, ha'.2, congrArg Prod.snd hp⟩)
    have hGe1 : evalOp (.ge ComparableDType.int Broadcast.nil (.ref .int [] "i_t") (.constInt 0)) u16₁ = some (Tile.scalar true) := by
      have hit16 : u16₁.regs .int [] "i_t" = some (Tile.scalar (kNat : Int)) := by
        rw [hR16]; simp [u15₁, u14₁, u13₁, u12₁, mkPre, BlockState.setReg]
      unfold evalOp; simp [hit16, Tile.cop, ComparableDType.ge]
    have hGe2 : evalOp (.ge ComparableDType.int Broadcast.nil (.ref .int [] "i_t") (.constInt 0)) u16₂ = some (Tile.scalar true) :=
      (evalOp_pure_eq _ hAg16 (by solve_safeAt)).symm.trans hGe1
    obtain ⟨vBZ1, hBZ1, hBZ2, hAg17⟩ := stepStmt_assign_opaque_agree "b_z"
      (.add NumericDType.real Broadcast.nil.consSame (.ref .real [BS] "b_z")
        (.reduceSum (shape := [c.BT, BS]) ⟨0, by simp⟩ false (.ref .real [c.BT, BS] "b_s")))
      hAg16 (evalOp_ex_add
        ⟨bzV, by rw [evalOp_ref, hR16]; simp [u15₁, u14₁, u13₁, u12₁, mkPre, u0₁, BlockState.setReg, hBZ]⟩
        (evalOp_ex_reduceSum (sh := [c.BT, BS]) ⟨0, by simp⟩ false
          ⟨vBS, by rw [evalOp_ref, hR16]; simp [u15₁, u14₁, BlockState.setReg]⟩))
    let u17₁ := u16₁.setReg "b_z" .real [BS] vBZ1
    let u17₂ := u16₂.setReg "b_z" .real [BS] vBZ1
    have hBody : ∀ (u0 u12 u16 : BlockState),
        stepStmts ((reversedCumsumLoopBody h c).take 12) u0 = some u12 →
        evalOp (.load h.inputDType.toTileDType (.ptr (.ref .ptr [c.BT, BS] "p_s"))
          (.maskOther (.ref .bool [c.BT, BS] "active") (.broadcast (.castFloat .real h.inputDType (.const 0)) [c.BT, BS]))) u12 = some vLd →
        stepStmt (.assign .real [c.BT, BS] "b_s" (.castFloat h.inputDType .real (.ref h.inputDType.toTileDType [c.BT, BS] "__veritile_load_0")))
          (u12.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd) =
          some ((u12.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd).setReg "b_s" .real [c.BT, BS] vBS) →
        stepStmt (.assign .real [c.BT, BS] "b_c"
          (.add NumericDType.real Broadcast.nil.consSame.consL
            (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .real [BS] "b_z"))
            (.castFloat .fp32 .real (.dotTyped .fp32 .real .fp32 (batch := [])
              (.ref .fp32 [c.BT, c.BT] "m_s") (.ref .real [c.BT, BS] "b_s") dotOpts))))
          ((u12.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd).setReg "b_s" .real [c.BT, BS] vBS) =
          some (((u12.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd).setReg "b_s" .real [c.BT, BS] vBS).setReg "b_c" .real [c.BT, BS] vBC) →
        stepStmt (.store h.outputDType.toTileDType [c.BT, BS] (.ptr (.ref .ptr [c.BT, BS] "p_z"))
          (.castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c")))
          (.mask (.ref .bool [c.BT, BS] "active")))
          (((u12.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT, BS] vLd).setReg "b_s" .real [c.BT, BS] vBS).setReg "b_c" .real [c.BT, BS] vBC) = some u16 →
        evalOp (.ge ComparableDType.int Broadcast.nil (.ref .int [] "i_t") (.constInt 0)) u16 = some (Tile.scalar true) →
        stepStmt (.assign .real [BS] "b_z"
          (.add NumericDType.real Broadcast.nil.consSame (.ref .real [BS] "b_z")
            (.reduceSum (shape := [c.BT, BS]) ⟨0, by simp⟩ false (.ref .real [c.BT, BS] "b_s")))) u16 =
          some (u16.setReg "b_z" .real [BS] vBZ1) →
        stepStmts (reversedCumsumLoopBody h c) u0 = some (u16.setReg "b_z" .real [BS] vBZ1) := by
      intro u0 u12 u16 hp h13 h14 h15 h16 hge h17
      rw [← List.take_append_drop 12 (reversedCumsumLoopBody h c), stepStmts.append_some hp]
      have hD12 : (reversedCumsumLoopBody h c).drop 12 =
          [ .assign h.inputDType.toTileDType [c.BT, BS] "__veritile_load_0"
              (.load h.inputDType.toTileDType (.ptr (.ref .ptr [c.BT, BS] "p_s"))
                (.maskOther (.ref .bool [c.BT, BS] "active") (.broadcast (.castFloat .real h.inputDType (.const 0)) [c.BT, BS]))),
            .assign .real [c.BT, BS] "b_s" (.castFloat h.inputDType .real (.ref h.inputDType.toTileDType [c.BT, BS] "__veritile_load_0")),
            .assign .real [c.BT, BS] "b_c"
              (.add NumericDType.real Broadcast.nil.consSame.consL
                (.expandDim (shape := [BS]) ⟨0, by simp⟩ (.ref .real [BS] "b_z"))
                (.castFloat .fp32 .real (.dotTyped .fp32 .real .fp32 (batch := [])
                  (.ref .fp32 [c.BT, c.BT] "m_s") (.ref .real [c.BT, BS] "b_s") dotOpts))),
            .store h.outputDType.toTileDType [c.BT, BS] (.ptr (.ref .ptr [c.BT, BS] "p_z"))
              (.castFloat .real h.outputDType (.withPrecision .real .fp32 (.ref .real [c.BT, BS] "b_c")))
              (.mask (.ref .bool [c.BT, BS] "active")),
            .ifThen (.ge ComparableDType.int Broadcast.nil (.ref .int [] "i_t") (.constInt 0))
              [.assign .real [BS] "b_z"
                (.add NumericDType.real Broadcast.nil.consSame (.ref .real [BS] "b_z")
                  (.reduceSum (shape := [c.BT, BS]) ⟨0, by simp⟩ false (.ref .real [c.BT, BS] "b_s")))] ] := rfl
      rw [hD12, stepStmts.cons_some (by unfold stepStmt; rw [h13]; rfl),
          stepStmts.cons_some (by exact h14), stepStmts.cons_some (by exact h15),
          stepStmts.cons_some (by exact h16),
          stepStmts.cons_some (by rw [stepStmt_ifThen_eq hge]; simp only [↓reduceIte]; rw [stepStmts.cons_some (by exact h17), stepStmts.nil]),
          stepStmts.nil]
    rw [hBody u0₁ u12₁ u16₁ hP12_1 hLd1 hBS1 hBC1 hSt1 hGe1 hBZ1,
        hBody u0₂ u12₂ u16₂ hP12_2 hLd2 hBS2 hBC2 hSt2 hGe2 hBZ2]
    have hAgNext : u17₁.AgreeOn (fun r o => reversedCumsumRead h i_s i_bh (r, o) ∨
        (r = h.output ∧ ∃ t l, (1 - (cur + (1 : Nat))).toNat * c.BT ≤ t ∧ t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
          o = i_bh * (h.T * h.S) + t * h.S + (i_s * BS + l))) u17₂ := by
      refine agreeOn_mono hAg17 fun r o ho => ?_
      rcases ho with hRd | ⟨hr, t, l, htGe, htT, hl, hs, haddr⟩
      · exact Or.inl (Or.inl hRd)
      · have hNextK : (1 - (cur + (1 : Nat))).toNat = kNat := by omega
        have hCurK1 : (1 - cur).toNat = kNat + 1 := by omega
        rw [hNextK] at htGe
        by_cases htHi : (kNat + 1) * c.BT ≤ t
        · exact Or.inl (Or.inr ⟨hr, t, l, by rw [hCurK1]; exact htHi, htT, hl, hs, haddr⟩)
        · have hjLt : t - kNat * c.BT < c.BT := by rw [Nat.add_mul, Nat.one_mul] at htHi; omega
          refine Or.inr ⟨(⟨t - kNat * c.BT, hjLt⟩, ⟨l, hl⟩, PUnit.unit), ?_, ?_⟩
          · simp only [activeV, Bool.and_eq_true, decide_eq_true_eq]
            exact ⟨by omega, hs⟩
          · have ha : activeV.data (⟨t - kNat * c.BT, hjLt⟩, ⟨l, hl⟩, PUnit.unit) = true := by
              simp only [activeV, Bool.and_eq_true, decide_eq_true_eq]; exact ⟨by omega, hs⟩
            rw [hPzOff _ ha]
            have hEqT : kNat * c.BT + (t - kNat * c.BT) = t := by omega
            rw [hEqT, hr, haddr]
    obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hAgF⟩ := ih (cur + (1 : Nat)) (by omega) (by omega) u17₁ u17₂ vBZ1 hAgNext
      (by simp [u17₁, BlockState.setReg, hR16, u15₁, u14₁, u13₁, u12₁, mkPre, u0₁, hIS])
      (by simp [u17₁, BlockState.setReg, hR16, u15₁, u14₁, u13₁, u12₁, mkPre, u0₁, hIBH])
      (by simp [u17₁, BlockState.setReg, hR16, u15₁, u14₁, u13₁, u12₁, mkPre, u0₁, hMS])
      (by simp [u17₁, BlockState.setReg])
    refine ⟨F₁, F₂, hF1, hF2, ?_, ?_, hAgF⟩
    · intro r o hnot
      have hm1 : u15₁.mem = s₁.mem := by simp [u15₁, u14₁, u13₁, u12₁, mkPre, u0₁, BlockState.setReg]
      have hm2 : u17₁.mem = u16₁.mem := rfl
      exact (congrFun (congrFun hm1 r) o).symm.trans ((hW1 r o hnot).trans ((congrFun (congrFun hm2 r) o).symm.trans (hWF1 r o hnot)))
    · intro r o hnot
      have hm1 : u15₂.mem = s₂.mem := by simp [u15₂, u14₂, u13₂, u12₂, mkPre, u0₂, BlockState.setReg]
      have hm2 : u17₂.mem = u16₂.mem := rfl
      exact (congrFun (congrFun hm1 r) o).symm.trans ((hW2 r o hnot).trans ((congrFun (congrFun hm2 r) o).symm.trans (hWF2 r o hnot)))

/-- Row 6 (`reversed_cumsum`): every written cell lies in `h.output` within
`[0, h.B * h.H * (h.T * h.S))`. -/
theorem reversed_cumsum_foot_inBounds (h : Call) (G_s G_bh : Nat)
    (hGbh : G_bh ≤ h.B * h.H)
    (idx : GridIndex ⟨[G_s, G_bh]⟩) (r : RegionName) (o : Nat)
    (ha : reversedCumsumOwn h (idx.toPids 0) (idx.toPids 1) (r, o)) :
    o < regionAlloc h.output (h.B * h.H * (h.T * h.S)) r := by
  rcases ha with ⟨rfl, t, l, ht, _, hs, rfl⟩
  have hBhLt : idx.toPids 1 < h.B * h.H := lt_of_lt_of_le (grid2_pid1_lt idx) hGbh
  have htS : (t + 1) * h.S ≤ h.T * h.S := Nat.mul_le_mul_right h.S ht
  rw [Nat.add_mul, Nat.one_mul] at htS
  have hBhS : (idx.toPids 1 + 1) * (h.T * h.S) ≤ (h.B * h.H) * (h.T * h.S) := Nat.mul_le_mul_right _ hBhLt
  rw [Nat.add_mul, Nat.one_mul] at hBhS
  simp only [regionAlloc, ↓reduceIte]; omega

/-- Whole-grid structural theorem for `reversed_cumsum` (`ReversedCumsum.Kernels.sourceKernel`)
over any 2D grid `⟨[G_s, G_bh]⟩` with `0 < c.BT`. Contiguous layout gives unconditional
cross-program write disjointness without extra stride hypotheses. -/
theorem reversed_cumsum_structural (h : Call) (c : Config) (G_s G_bh : Nat)
    (hBT : 0 < c.BT) (hGbh : G_bh ≤ h.B * h.H) (s : BlockState) :
    GridStructural
      (sourceKernel h c).toAlgKernel
      ⟨[G_s, G_bh]⟩
      (fun idx => reversedCumsumOwn h (idx.toPids 0) (idx.toPids 1))
      (fun idx => reversedCumsumRead h (idx.toPids 0) (idx.toPids 1))
      (regionAlloc h.output (h.B * h.H * (h.T * h.S)))
      s := by
  let k := (sourceKernel h c).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G_s, G_bh]⟩),
      ProgramStructural k
        (reversedCumsumOwn h (idx.toPids 0) (idx.toPids 1))
        (reversedCumsumRead h (idx.toPids 0) (idx.toPids 1))
        (st.withGridIndex idx) := by
    intro st idx
    apply ProgramStructural.ofLockstep
    intro st₁ st₂ hAg hpids _ _ _
    let i_s := idx.toPids 0
    let i_bh := idx.toPids 1
    have hp0_1 : st₁.pids 0 = i_s := by rw [hpids]; rfl
    have hp1_1 : st₁.pids 1 = i_bh := by rw [hpids]; rfl
    let m_sV : Tile .fp32 [c.BT, c.BT] := ⟨fun j => if j.1.val ≤ j.2.1.val then FloatDType.fp32.ofReal 1.0 else FloatDType.fp32.ofReal 0.0⟩
    let bz0V : Tile .real [BS] := ⟨fun _ => some 0⟩
    let mkInit (bs : BlockState) : BlockState :=
      ((((bs.setReg "i_s" .int [] (Tile.scalar (i_s : Int))).setReg
        "i_bh" .int [] (Tile.scalar (i_bh : Int))).setReg
        "o_i" .nat [c.BT] (Tile.vec fun j => j.val)).setReg
        "m_s" .fp32 [c.BT, c.BT] m_sV).setReg
        "b_z" .real [BS] bz0V
    have hPre4 : ∀ (bs : BlockState), bs.pids 0 = i_s → bs.pids 1 = i_bh →
        stepStmts (k.body.take 4) bs = some (mkInit bs) := by
      intro bs hp0 hp1
      dsimp only [k, sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take, mkInit]
      let p1 := bs.setReg "i_s" .int [] (Tile.scalar (i_s : Int))
      let p2 := p1.setReg "i_bh" .int [] (Tile.scalar (i_bh : Int))
      let p3 := p2.setReg "o_i" .nat [c.BT] (Tile.vec fun j => j.val)
      let p4 := p3.setReg "m_s" .fp32 [c.BT, c.BT] m_sV
      let p5 := p4.setReg "b_z" .real [BS] bz0V
      rw [stepStmts.cons_some (s' := p2) (by
        rw [stepStmt_ifThen_eq (b := true) (by simp [evalOp])]
        simp only [↓reduceIte]
        rw [stepStmts.cons_some (s' := p1) (by simp [stepStmt, evalOp, hp0, p1]),
            stepStmts.cons_some (s' := p2) (by simp [stepStmt, evalOp, hp1, p2, p1]), stepStmts.nil])]
      rw [stepStmts.cons_some (s' := p3) (by simp [stepStmt, p3])]
      rw [stepStmts.cons_some (s' := p4) (by
        have hE1 : evalOp (shape := [c.BT, 1]) (.expandDim (shape := [c.BT]) ⟨1, by simp⟩ (.ref .nat [c.BT] "o_i")) p3 =
            some (Tile.expandDim ⟨1, by simp⟩ (Tile.vec fun j => j.val)) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p3 (by simp [p3, BlockState.setReg])
        have hE2 : evalOp (shape := [1, c.BT]) (.expandDim (shape := [c.BT]) ⟨0, by simp⟩ (.ref .nat [c.BT] "o_i")) p3 =
            some (Tile.expandDim ⟨0, by simp⟩ (Tile.vec fun j => j.val)) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ _ p3 (by simp [p3, BlockState.setReg])
        have hB1 : evalOp (dtype := .fp32) ((Op.constFloat FloatDType.fp32 1.0).broadcast [c.BT, c.BT]) p3 =
            some ⟨fun _ => FloatDType.fp32.ofReal 1.0⟩ := by unfold evalOp; unfold evalOp; rfl
        have hB0 : evalOp (dtype := .fp32) ((Op.constFloat FloatDType.fp32 0.0).broadcast [c.BT, c.BT]) p3 =
            some ⟨fun _ => FloatDType.fp32.ofReal 0.0⟩ := by unfold evalOp; unfold evalOp; rfl
        unfold stepStmt
        simp only [evalOp, hE1, hE2, hB1, hB0, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p3.setReg "m_s" .fp32 [c.BT, c.BT]); apply tile_ext; intro i; rcases i with ⟨i0, i1, ⟨⟩⟩
        simp only [m_sV, Tile.select, Tile.cop, Tile.expandDim, Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex,
          TileShape.dropInsertedIndex, ComparableDType.le]; by_cases hg : i0.val ≤ i1.val <;> simp [hg])]
      rw [stepStmts.cons_some (s' := p5) (by unfold stepStmt; unfold evalOp; simp [p5, bz0V])]
      exact stepStmts.nil
    let s4₁ := mkInit st₁
    let s4₂ := mkInit st₂
    have hP1 := hPre4 st₁ hp0_1 hp1_1
    have hP2 := hPre4 st₂ (by rw [← hAg.pids]; exact hp0_1) (by rw [← hAg.pids]; exact hp1_1)
    let q : Nat := (h.T + c.BT - 1) / c.BT
    let lo : Int := 0 - ((q : Int) - 1)
    have hLoSub : 1 - lo = (q : Int) := by dsimp only [lo]; omega
    have hLoLe : lo ≤ 1 := by
      have hqnn : (0 : Int) ≤ (q : Int) := Int.natCast_nonneg q
      omega
    have hLoToNat : (1 - lo).toNat = q := by rw [hLoSub]; exact Int.toNat_natCast q
    have hAg4 : s4₁.AgreeOn (fun r o => reversedCumsumRead h i_s i_bh (r, o) ∨
        (r = h.output ∧ ∃ t l, (1 - lo).toNat * c.BT ≤ t ∧ t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
          o = i_bh * (h.T * h.S) + t * h.S + (i_s * BS + l))) s4₂ := by
      have hBase : st₁.AgreeOn (fun r o => reversedCumsumRead h i_s i_bh (r, o) ∨
          (r = h.output ∧ ∃ t l, (1 - lo).toNat * c.BT ≤ t ∧ t < h.T ∧ l < BS ∧ i_s * BS + l < h.S ∧
            o = i_bh * (h.T * h.S) + t * h.S + (i_s * BS + l))) st₂ :=
        agreeOn_mono hAg fun r o ho => by
        rcases ho with hRd | ⟨_, t, _, htGe, htT, _⟩
        · exact hRd
        · rw [hLoToNat] at htGe
          have hTle : h.T ≤ q * c.BT := nat_le_cdiv_mul' h.T c.BT hBT
          omega
      exact ((((hBase.setReg "i_s" .int [] (Tile.scalar (i_s : Int))).setReg
        "i_bh" .int [] (Tile.scalar (i_bh : Int))).setReg
        "o_i" .nat [c.BT] (Tile.vec fun j => j.val)).setReg
        "m_s" .fp32 [c.BT, c.BT] m_sV).setReg
        "b_z" .real [BS] bz0V
    obtain ⟨F₁, F₂, hLoop1, hLoop2, hW1, hW2, hAgF⟩ :=
      reversed_cumsum_loop_lockstep h c i_s i_bh m_sV
        q lo hLoToNat.symm hLoLe s4₁ s4₂ bz0V hAg4
        (by simp [s4₁, mkInit, BlockState.setReg]) (by simp [s4₁, mkInit, BlockState.setReg])
        (by simp [s4₁, mkInit, BlockState.setReg]) (by simp [s4₁, mkInit, BlockState.setReg])
    have hStitch : ∀ (bs s4 F : BlockState),
        stepStmts (k.body.take 4) bs = some s4 →
        stepForRangeIntAux "__rev_i_t" lo 1 1 (reversedCumsumLoopBody h c) s4 = some F →
        exec k bs = some F := by
      intro bs s4 F hp hlp
      change stepStmts k.body bs = some F
      rw [← List.take_append_drop 4 k.body, stepStmts.append_some hp]
      have hD4 : k.body.drop 4 =
          [.forRangeInt "__rev_i_t"
            (.sub NumericDType.int Broadcast.nil (.constInt 0)
              (.sub NumericDType.int Broadcast.nil
                (.castNatToInt (.div NumericDType.nat Broadcast.nil
                  (.sub NumericDType.nat Broadcast.nil (.add NumericDType.nat Broadcast.nil (.constNat h.T) (.constNat c.BT)) (.constNat 1))
                  (.constNat c.BT)))
                (.constInt 1)))
            (.constInt 1) (.constNat 1) (reversedCumsumLoopBody h c)] := rfl
      rw [hD4, stepStmts.cons_some (by
        rw [stepStmt_forRangeInt_eq (loV := lo) (hiV := 1) (stepV := 1)
          (by simp [evalOp, lo, q, Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.div]) (by simp) (by simp)]
        exact hlp), stepStmts.nil]
    refine ⟨F₁, F₂, hStitch st₁ s4₁ F₁ hP1 hLoop1, hStitch st₂ s4₂ F₂ hP2 hLoop2,
      fun r o hnot => hW1 r o hnot, fun r o hnot => hW2 r o hnot,
      agreeOn_mono hAgF fun r o ho => Or.inr ho⟩
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (reversed_cumsum_foot_inBounds h G_s G_bh hGbh)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, t1, l1, ht1, hl1, hs1, ho1⟩
    rcases h₂ with ⟨_, t2, l2, ht2, hl2, hs2, ho2⟩
    have hEq := ho1.symm.trans ho2
    have hPosS : 0 < h.S := by omega
    have hTS1 : t1 * h.S + (i₁.toPids 0 * BS + l1) < h.T * h.S := by
      have : (t1 + 1) * h.S ≤ h.T * h.S := Nat.mul_le_mul_right h.S ht1
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hTS2 : t2 * h.S + (i₂.toPids 0 * BS + l2) < h.T * h.S := by
      have : (t2 + 1) * h.S ≤ h.T * h.S := Nat.mul_le_mul_right h.S ht2
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hbhEq : i₁.toPids 1 = i₂.toPids 1 := by
      by_contra hne_bh
      rcases Nat.lt_or_gt_of_ne hne_bh with hlt | hgt
      · have : (i₁.toPids 1 + 1) * (h.T * h.S) ≤ i₂.toPids 1 * (h.T * h.S) :=
          Nat.mul_le_mul_right (h.T * h.S) hlt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      · have : (i₂.toPids 1 + 1) * (h.T * h.S) ≤ i₁.toPids 1 * (h.T * h.S) :=
          Nat.mul_le_mul_right (h.T * h.S) hgt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hRem : t1 * h.S + (i₁.toPids 0 * BS + l1) = t2 * h.S + (i₂.toPids 0 * BS + l2) := by
      rw [hbhEq] at hEq; omega
    have htEq : t1 = t2 := by
      by_contra hne_t
      rcases Nat.lt_or_gt_of_ne hne_t with hlt | hgt
      · have : (t1 + 1) * h.S ≤ t2 * h.S := Nat.mul_le_mul_right h.S hlt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      · have : (t2 + 1) * h.S ≤ t1 * h.S := Nat.mul_le_mul_right h.S hgt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hColEq : i₁.toPids 0 * BS + l1 = i₂.toPids 0 * BS + l2 := by
      rw [htEq] at hRem; omega
    have hsEq : i₁.toPids 0 = i₂.toPids 0 := by
      have hBS : BS = 32 := rfl; rw [hBS] at hColEq hl1 hl2; omega
    exact hne (grid2_ext hsEq hbhEq)

end ReversedCumsumRow

/-! ### Row 5: `decay_cumsum` (`forwardKernel`, `prepareKernel`, `backwardKernel`, all `Storage` profiles)

`VeriTile.Bench.Repairs.DecayCumsum` provides three 3D-grid `(G_k, G_c, G_bh)` kernels over
`Storage ∈ {.fp16, .bf16, .fp32}`:
- `forwardKernel gate`: masked `BT`-step cumulative sum `g → g_o` along each chunk `i_c`.
- `prepareKernel source gate`: loads unmasked `last_decay` at chunk end `i_c * BT + BT - 1`
  (all `BK` lanes) and runs a `BT`-step masked loop `q, k, g → qg, kg`. Requires `0 < BT`.
- `backwardKernel source gate`: reverse `BT`-step masked loop (`j = BT - 1` down to `0`)
  reading `dq_inner, dq_inter, dk_inner, dk_inter, q, k, g` and updating `dq_inter, dk_inter, dg`
  in place. Requires `0 < BT`.

The Python launcher (`decay_cumsum.py`) passes `head_stride = T * width`, `G_c = T / BT`,
`DK = width`, satisfying `G_c * BT * DK ≤ s_qk_h`, so distinct `(i_k, i_c, i_bh)` tiles have
pairwise disjoint write footprints. All proofs are purely structural (opaque FP payload;
zero FP value, rounding, NaN, or tie claims). -/
section DecayCumsumRow

open VeriTile.Bench.Repairs.DecayCumsum
open VeriTile.Bench.TritonBenchG.DecayCumsum.TypedSource

private def storageDType : Storage → FloatDType
  | .fp16 => .fp16
  | .bf16 => .bf16
  | .fp32 => .real

private def zeroOtherOp (st : Storage) (BK : Nat) : Op (storageDType st).toTileDType [BK] :=
  match st with
  | .fp16 => Op.broadcast (Op.castFloat .real .fp16 (Op.const 0)) [BK]
  | .bf16 => Op.broadcast (Op.castFloat .real .bf16 (Op.const 0)) [BK]
  | .fp32 => Op.broadcast (Op.const 0) [BK]

private def toRealOp (st : Storage) (BK : Nat) (reg : RegName) : Op .real [BK] :=
  match st with
  | .fp16 => Op.castFloat .fp16 .real (Op.ref .fp16 [BK] reg)
  | .bf16 => Op.castFloat .bf16 .real (Op.ref .bf16 [BK] reg)
  | .fp32 => Op.ref .real [BK] reg

private def storeCastOp (st : Storage) (BK : Nat) (reg : RegName) : Op (storageDType st).toTileDType [BK] :=
  match st with
  | .fp16 => Op.castFloat .real .fp16 (Op.withPrecision .real .fp32 (Op.ref .real [BK] reg))
  | .bf16 => Op.castFloat .real .bf16 (Op.withPrecision .real .fp32 (Op.ref .real [BK] reg))
  | .fp32 => Op.castFloat .real .real (Op.ref .real [BK] reg)

private def implicitStoreOp (st : Storage) (BK : Nat) (reg : RegName) : Op (storageDType st).toTileDType [BK] :=
  match st with
  | .fp16 => Op.castFloat .real .fp16 (Op.withPrecision .real .fp32 (Op.ref .real [BK] reg))
  | .bf16 => Op.castFloat .real .bf16 (Op.withPrecision .real .fp32 (Op.ref .real [BK] reg))
  | .fp32 => Op.ref .real [BK] reg

private theorem evalOp_zeroOtherOp_eq (st : Storage) (BK : Nat) (u₁ u₂ : BlockState) :
    ∃ v, evalOp (zeroOtherOp st BK) u₁ = some v ∧ evalOp (zeroOtherOp st BK) u₂ = some v := by
  cases st
  · exact ⟨⟨fun _ => FloatDType.cast .real .fp16 (some 0)⟩,
      by dsimp only [zeroOtherOp]; unfold evalOp; unfold evalOp; unfold evalOp; rfl,
      by dsimp only [zeroOtherOp]; unfold evalOp; unfold evalOp; unfold evalOp; rfl⟩
  · exact ⟨⟨fun _ => FloatDType.cast .real .bf16 (some 0)⟩,
      by dsimp only [zeroOtherOp]; unfold evalOp; unfold evalOp; unfold evalOp; rfl,
      by dsimp only [zeroOtherOp]; unfold evalOp; unfold evalOp; unfold evalOp; rfl⟩
  · exact ⟨⟨fun _ => some 0⟩,
      by dsimp only [zeroOtherOp]; unfold evalOp; unfold evalOp; rfl,
      by dsimp only [zeroOtherOp]; unfold evalOp; unfold evalOp; rfl⟩

private theorem evalOp_toRealOp_ex (st : Storage) (BK : Nat) (reg : RegName)
    {u : BlockState} (v : Tile (storageDType st).toTileDType [BK])
    (h1 : u.regs (storageDType st).toTileDType [BK] reg = some v) :
    ∃ rv, evalOp (toRealOp st BK reg) u = some rv := by
  cases st
  · dsimp only [storageDType, FloatDType.toTileDType] at v h1 ⊢
    exact ⟨⟨fun i => FloatDType.cast .fp16 .real (v.data i)⟩, by dsimp only [toRealOp]; unfold evalOp; simp [h1]⟩
  · dsimp only [storageDType, FloatDType.toTileDType] at v h1 ⊢
    exact ⟨⟨fun i => FloatDType.cast .bf16 .real (v.data i)⟩, by dsimp only [toRealOp]; unfold evalOp; simp [h1]⟩
  · dsimp only [storageDType, FloatDType.toTileDType] at v h1 ⊢
    exact ⟨v, by dsimp only [toRealOp]; simp [h1]⟩

private theorem safeAt_toRealOp (st : Storage) (BK : Nat) (reg : RegName) (u : BlockState) :
    (toRealOp st BK reg).SafeAt (fun _ => 0) u := by
  cases st <;> (dsimp only [toRealOp]; solve_safeAt)

private theorem evalOp_storeCastOp_agree (st : Storage) (BK : Nat) (reg : RegName)
    {u₁ u₂ : BlockState} {v : Tile .real [BK]}
    (h1 : u₁.regs .real [BK] reg = some v) (h2 : u₂.regs .real [BK] reg = some v) :
    ∃ sv, evalOp (storeCastOp st BK reg) u₁ = some sv ∧ evalOp (storeCastOp st BK reg) u₂ = some sv := by
  cases st
  · refine ⟨⟨fun i => FloatDType.cast .real .fp16 (v.data i)⟩, ?_, ?_⟩
    · dsimp only [storeCastOp]; unfold evalOp; unfold evalOp; simp [h1]; rfl
    · dsimp only [storeCastOp]; unfold evalOp; unfold evalOp; simp [h2]; rfl
  · refine ⟨⟨fun i => FloatDType.cast .real .bf16 (v.data i)⟩, ?_, ?_⟩
    · dsimp only [storeCastOp]; unfold evalOp; unfold evalOp; simp [h1]; rfl
    · dsimp only [storeCastOp]; unfold evalOp; unfold evalOp; simp [h2]; rfl
  · refine ⟨⟨fun i => FloatDType.cast .real .real (v.data i)⟩, ?_, ?_⟩
    · dsimp only [storeCastOp]; unfold evalOp; simp [h1]; rfl
    · dsimp only [storeCastOp]; unfold evalOp; simp [h2]; rfl

private theorem evalOp_implicitStoreOp_agree (st : Storage) (BK : Nat) (reg : RegName)
    {u₁ u₂ : BlockState} {v : Tile .real [BK]}
    (h1 : u₁.regs .real [BK] reg = some v) (h2 : u₂.regs .real [BK] reg = some v) :
    ∃ sv, evalOp (implicitStoreOp st BK reg) u₁ = some sv ∧ evalOp (implicitStoreOp st BK reg) u₂ = some sv := by
  cases st
  · refine ⟨⟨fun i => FloatDType.cast .real .fp16 (v.data i)⟩, ?_, ?_⟩
    · dsimp only [implicitStoreOp]; unfold evalOp; unfold evalOp; simp [h1]; rfl
    · dsimp only [implicitStoreOp]; unfold evalOp; unfold evalOp; simp [h2]; rfl
  · refine ⟨⟨fun i => FloatDType.cast .real .bf16 (v.data i)⟩, ?_, ?_⟩
    · dsimp only [implicitStoreOp]; unfold evalOp; unfold evalOp; simp [h1]; rfl
    · dsimp only [implicitStoreOp]; unfold evalOp; unfold evalOp; simp [h2]; rfl
  · exact ⟨v, by dsimp only [implicitStoreOp]; unfold evalOp; exact h1,
              by dsimp only [implicitStoreOp]; unfold evalOp; exact h2⟩

private theorem evalOp_load_region_none_agree {dt : TileDType} {sh : TileShape}
    {reg : Region dt} {off : Op .nat sh} {pad : PaddingOption} {s₁ s₂ : BlockState} {ov : Tile .nat sh}
    (ho1 : evalOp off s₁ = some ov) (ho2 : evalOp off s₂ = some ov)
    (hMem : ∀ i, s₁.mem (Region.cast reg) (ov.data i) = s₂.mem (Region.cast reg) (ov.data i)) :
    ∃ v : Tile dt sh,
      evalOp (.load dt (.region reg off) .none pad) s₁ = some v ∧
      evalOp (.load dt (.region reg off) .none pad) s₂ = some v := by
  refine ⟨⟨fun i => s₁.readMemValue dt (Region.cast reg) (ov.data i)⟩,
    evalOp_load_region_none_eq ho1, ?_⟩
  rw [evalOp_load_region_none_eq ho2]
  congr 1; apply tile_ext; intro i
  exact (BlockState.readMemValue_congr dt (hMem i)).symm

private theorem decay_addr_injective {G_c s_qk_h BT BK DK : Nat}
    (hHead : G_c * BT * DK ≤ s_qk_h)
    {ik1 ic1 ibh1 t1 l1 ik2 ic2 ibh2 t2 l2 : Nat}
    (hic1 : ic1 < G_c) (hic2 : ic2 < G_c)
    (ht1 : t1 < BT) (ht2 : t2 < BT)
    (hl1 : l1 < BK) (hl2 : l2 < BK)
    (hk1 : ik1 * BK + l1 < DK) (hk2 : ik2 * BK + l2 < DK)
    (hEq : ibh1 * s_qk_h + (ic1 * BT + t1) * DK + (ik1 * BK + l1) =
           ibh2 * s_qk_h + (ic2 * BT + t2) * DK + (ik2 * BK + l2)) :
    ik1 = ik2 ∧ ic1 = ic2 ∧ ibh1 = ibh2 := by
  have hRem1 : (ic1 * BT + t1) * DK + (ik1 * BK + l1) < s_qk_h := by
    have h1 : (ic1 * BT + t1) * DK + (ik1 * BK + l1) < (ic1 * BT + t1 + 1) * DK := by
      simp only [Nat.add_mul, Nat.one_mul]; omega
    have h2 : ic1 * BT + t1 + 1 ≤ (ic1 + 1) * BT := by simp only [Nat.add_mul, Nat.one_mul]; omega
    have h3 : (ic1 + 1) * BT ≤ G_c * BT := Nat.mul_le_mul_right BT hic1
    have h4 : (ic1 * BT + t1 + 1) * DK ≤ G_c * BT * DK := Nat.mul_le_mul_right DK (Nat.le_trans h2 h3)
    omega
  have hRem2 : (ic2 * BT + t2) * DK + (ik2 * BK + l2) < s_qk_h := by
    have h1 : (ic2 * BT + t2) * DK + (ik2 * BK + l2) < (ic2 * BT + t2 + 1) * DK := by
      simp only [Nat.add_mul, Nat.one_mul]; omega
    have h2 : ic2 * BT + t2 + 1 ≤ (ic2 + 1) * BT := by simp only [Nat.add_mul, Nat.one_mul]; omega
    have h3 : (ic2 + 1) * BT ≤ G_c * BT := Nat.mul_le_mul_right BT hic2
    have h4 : (ic2 * BT + t2 + 1) * DK ≤ G_c * BT * DK := Nat.mul_le_mul_right DK (Nat.le_trans h2 h3)
    omega
  have hibh : ibh1 = ibh2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (ibh1 + 1) * s_qk_h ≤ ibh2 * s_qk_h := Nat.mul_le_mul_right s_qk_h hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (ibh2 + 1) * s_qk_h ≤ ibh1 * s_qk_h := Nat.mul_le_mul_right s_qk_h hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hRemEq : (ic1 * BT + t1) * DK + (ik1 * BK + l1) = (ic2 * BT + t2) * DK + (ik2 * BK + l2) := by
    rw [hibh] at hEq; omega
  have hCtEq : ic1 * BT + t1 = ic2 * BT + t2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (ic1 * BT + t1 + 1) * DK ≤ (ic2 * BT + t2) * DK := Nat.mul_le_mul_right DK hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (ic2 * BT + t2 + 1) * DK ≤ (ic1 * BT + t1) * DK := Nat.mul_le_mul_right DK hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hic : ic1 = ic2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (ic1 + 1) * BT ≤ ic2 * BT := Nat.mul_le_mul_right BT hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (ic2 + 1) * BT ≤ ic1 * BT := Nat.mul_le_mul_right BT hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hColEq : ik1 * BK + l1 = ik2 * BK + l2 := by rw [hCtEq] at hRemEq; omega
  have hik : ik1 = ik2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (ik1 + 1) * BK ≤ ik2 * BK := Nat.mul_le_mul_right BK hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (ik2 + 1) * BK ≤ ik1 * BK := Nat.mul_le_mul_right BK hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  exact ⟨hik, hic, hibh⟩

/-- `decay_cumsum` `forwardKernel` projects cleanly to `AlgKernel` for all `Storage` profiles. -/
theorem decay_cumsum_forward_toAlgorithm_ok (gate : Storage) (g g_o : RegionName)
    (s_qk_h s_qk_t s_qk_d B H T BT BK DK : Nat) (scale : ℝ) :
    (forwardKernel gate g g_o s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgorithm? =
      Except.ok (forwardKernel gate g g_o s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel := by
  cases gate <;> rfl

/-- `decay_cumsum` `prepareKernel` projects cleanly to `AlgKernel` for all `(source, gate)` profiles. -/
theorem decay_cumsum_prepare_toAlgorithm_ok (source gate : Storage) (q k g qg kg : RegionName)
    (s_qk_h s_qk_t s_qk_d B H T BT BK DK : Nat) (scale : ℝ) :
    (prepareKernel source gate q k g qg kg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgorithm? =
      Except.ok (prepareKernel source gate q k g qg kg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel := by
  cases source <;> cases gate <;> rfl

/-- `decay_cumsum` `backwardKernel` projects cleanly to `AlgKernel` for all `(source, gate)` profiles. -/
theorem decay_cumsum_backward_toAlgorithm_ok (source gate : Storage)
    (dq_inner dq_inter dk_inner dk_inter q k g dg : RegionName)
    (s_qk_h s_qk_t s_qk_d B H T BT BK DK : Nat) (scale : ℝ) :
    (backwardKernel source gate dq_inner dq_inter dk_inner dk_inter q k g dg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgorithm? =
      Except.ok (backwardKernel source gate dq_inner dq_inter dk_inner dk_inter q k g dg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel := by
  cases source <;> cases gate <;> rfl

/-- Per-program write footprint of `decay_cumsum` `forwardKernel`. -/
def decayForwardOwn (g_o : RegionName) (s_qk_h BT BK DK i_k i_c i_bh : Nat) : WriteFootprint :=
  fun (r, o) => r = g_o ∧ ∃ t l, t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
    o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l)

/-- Tight per-program read domain of `decay_cumsum` `forwardKernel`. -/
def decayForwardRead (g : RegionName) (s_qk_h BT BK DK i_k i_c i_bh : Nat) : RegionName × Nat → Prop :=
  fun (r, o) => r = g ∧ ∃ t l, t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
    o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l)

private def decayForwardLoopBody (gate : Storage) (BK DK : Nat) : List Stmt :=
  [ .assign (storageDType gate).toTileDType [BK] "__veritile_load_0"
      (.load (storageDType gate).toTileDType (.ptr (.ref .ptr [BK] "p_g"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp gate BK)))
  , .assign .real [BK] "_g" (.castFloat (storageDType gate) .real (.ref (storageDType gate).toTileDType [BK] "__veritile_load_0"))
  , .assign .real [BK] "cum_decay"
      (.add .real Broadcast.nil.consSame (.ref .real [BK] "cum_decay")
        (.mul .real Broadcast.scalarR (.ref .real [BK] "_g") (.const 1.44269504)))
  , .store (storageDType gate).toTileDType [BK] (.ptr (.ref .ptr [BK] "p_go"))
      (storeCastOp gate BK "cum_decay") (.mask (.ref .bool [BK] "mask"))
  , .assign .ptr [BK] "p_g" (.ptrAdd Broadcast.scalarR (.ref .ptr [BK] "p_g") (.constNat DK))
  , .assign .ptr [BK] "p_go" (.ptrAdd Broadcast.scalarR (.ref .ptr [BK] "p_go") (.constNat DK)) ]

private theorem decay_forward_loop_lockstep (gate : Storage) (g g_o : RegionName)
    (s_qk_h BT BK DK i_k i_c i_bh : Nat) :
    ∀ (rem : Nat) (cur : Nat), rem = BT - cur → cur ≤ BT →
      ∀ (s₁ s₂ : BlockState) (cumV : Tile .real [BK]),
        let maskV : Tile .bool [BK] := ⟨fun j => decide (i_k * BK + j.1.val < DK)⟩
        let pgV : Tile .ptr [BK] := ⟨fun j => (g, i_bh * s_qk_h + (i_c * BT + cur) * DK + (i_k * BK + j.1.val))⟩
        let pgoV : Tile .ptr [BK] := ⟨fun j => (g_o, i_bh * s_qk_h + (i_c * BT + cur) * DK + (i_k * BK + j.1.val))⟩
        s₁.AgreeOn (fun r o => decayForwardRead g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
          (r = g_o ∧ ∃ t l, t < cur ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
            o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) s₂ →
        s₁.regs .bool [BK] "mask" = some maskV →
        s₁.regs .ptr [BK] "p_g" = some pgV →
        s₁.regs .ptr [BK] "p_go" = some pgoV →
        s₁.regs .real [BK] "cum_decay" = some cumV →
        ∃ F₁ F₂,
          stepForRangeIntAux "i" (cur : Int) (BT : Int) 1 (decayForwardLoopBody gate BK DK) s₁ = some F₁ ∧
          stepForRangeIntAux "i" (cur : Int) (BT : Int) 1 (decayForwardLoopBody gate BK DK) s₂ = some F₂ ∧
          BlockState.WriteWithin (decayForwardOwn g_o s_qk_h BT BK DK i_k i_c i_bh) s₁ F₁ ∧
          BlockState.WriteWithin (decayForwardOwn g_o s_qk_h BT BK DK i_k i_c i_bh) s₂ F₂ ∧
          F₁.AgreeOn (fun r o => decayForwardRead g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
            decayForwardOwn g_o s_qk_h BT BK DK i_k i_c i_bh (r, o)) F₂ := by
  intro rem
  induction rem with
  | zero =>
    intro cur hrem hle s₁ s₂ cumV maskV pgV pgoV hAg _ _ _ _
    have hEq : cur = BT := by omega
    subst hEq
    refine ⟨s₁, s₂, stepForRangeIntAux_ge Nat.one_ne_zero (le_refl _), stepForRangeIntAux_ge Nat.one_ne_zero (le_refl _),
      fun _ _ _ => rfl, fun _ _ _ => rfl, agreeOn_mono hAg fun r o ho => ?_⟩
    rcases ho with hRd | ⟨hr, t, l, ht, hl, hk, ho⟩
    · exact Or.inl hRd
    · exact Or.inr ⟨hr, t, l, ht, ht, hl, hk, ho⟩
  | succ rem ih =>
    intro cur hrem hle s₁ s₂ cumV maskV pgV pgoV hAg hMask hPg hPgo hCum
    have hLt : cur < BT := by omega
    let u0₁ := s₁.setReg "i" .int [] (Tile.scalar (cur : Int))
    let u0₂ := s₂.setReg "i" .int [] (Tile.scalar (cur : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg "i" .int [] (Tile.scalar (cur : Int))
    -- 0: load __veritile_load_0
    obtain ⟨othV, hOth1, hOth2⟩ := evalOp_zeroOtherOp_eq gate BK u0₁ u0₂
    obtain ⟨ldV, hLd1, hLd2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType gate).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_g") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp gate BK) (pad := .zero)
      (pv := pgV) (mv := maskV) (ov := othV)
      (by simp [u0₁, BlockState.setReg, hPg]) (by rw [evalOp_ref, ← hAg0.regs]; simp [u0₁, BlockState.setReg, hPg])
      (by simp [u0₁, BlockState.setReg, hMask]) (by rw [evalOp_ref, ← hAg0.regs]; simp [u0₁, BlockState.setReg, hMask])
      hOth1 hOth2
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg0.mem (Or.inl ⟨rfl, cur, j.1.val, hLt, j.1.isLt, hk, rfl⟩))
    let u1₁ := u0₁.setReg "__veritile_load_0" (storageDType gate).toTileDType [BK] ldV
    let u1₂ := u0₂.setReg "__veritile_load_0" (storageDType gate).toTileDType [BK] ldV
    have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg _ _ _ ldV
    -- 1: _g = castFloat __veritile_load_0
    let gV : Tile .real [BK] := ⟨fun j => FloatDType.cast (storageDType gate) .real (ldV.data j)⟩
    let u2₁ := u1₁.setReg "_g" .real [BK] gV
    let u2₂ := u1₂.setReg "_g" .real [BK] gV
    have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg _ _ _ gV
    -- 2: cum_decay
    obtain ⟨cumV', hCum1, hCum2, hAg3⟩ := stepStmt_assign_opaque_agree (d := .real) "cum_decay"
      (.add .real Broadcast.nil.consSame (.ref .real [BK] "cum_decay")
        (.mul .real Broadcast.scalarR (.ref .real [BK] "_g") (.const 1.44269504)))
      hAg2
      (evalOp_ex_add
        ⟨cumV, by simp [u2₁, u1₁, u0₁, BlockState.setReg, hCum]⟩
        (evalOp_ex_mul ⟨gV, by simp [u2₁, BlockState.setReg]⟩ evalOp_ex_const))
    let u3₁ := u2₁.setReg "cum_decay" .real [BK] cumV'
    let u3₂ := u2₂.setReg "cum_decay" .real [BK] cumV'
    have hAg3' : u3₁.AgreeOn _ u3₂ := hAg3
    -- 3: store p_go
    obtain ⟨sv, hSv1, hSv2⟩ := evalOp_storeCastOp_agree gate BK "cum_decay"
      (u₁ := u3₁) (u₂ := u3₂) (v := cumV')
      (by simp [u3₁, BlockState.setReg]) (by rw [← hAg3'.regs]; simp [u3₁, BlockState.setReg])
    obtain ⟨u4₁, u4₂, hSt1, hSt2, hW1, hW2, hR4, hAg4⟩ := stepStmt_store_ptr_mask_agree
      (dt := (storageDType gate).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_go") (val := storeCastOp gate BK "cum_decay") (m := .ref .bool [BK] "mask")
      (pv := pgoV) (vv := sv) (mv := maskV)
      (own := decayForwardOwn g_o s_qk_h BT BK DK i_k i_c i_bh) hAg3' hSv1 hSv2
      (by simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hMask])
      (by rw [evalOp_ref, ← hAg3'.regs]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hMask])
      (by simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPgo])
      (by rw [evalOp_ref, ← hAg3'.regs]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPgo])
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact ⟨rfl, cur, j.1.val, hLt, j.1.isLt, hk, rfl⟩)
    -- 4 & 5: p_g += DK, p_go += DK
    let pgV' : Tile .ptr [BK] := ⟨fun j => (g, i_bh * s_qk_h + (i_c * BT + (cur + 1)) * DK + (i_k * BK + j.1.val))⟩
    let pgoV' : Tile .ptr [BK] := ⟨fun j => (g_o, i_bh * s_qk_h + (i_c * BT + (cur + 1)) * DK + (i_k * BK + j.1.val))⟩
    let u5₁ := u4₁.setReg "p_g" .ptr [BK] pgV'
    let u5₂ := u4₂.setReg "p_g" .ptr [BK] pgV'
    let u6₁ := u5₁.setReg "p_go" .ptr [BK] pgoV'
    let u6₂ := u5₂.setReg "p_go" .ptr [BK] pgoV'
    have hPtrAdd : ∀ (bs : BlockState) (rn : RegName) (reg : RegionName),
        bs.regs .ptr [BK] rn = some ⟨fun j => (reg, i_bh * s_qk_h + (i_c * BT + cur) * DK + (i_k * BK + j.1.val))⟩ →
        stepStmt (.assign .ptr [BK] rn (.ptrAdd Broadcast.scalarR (.ref .ptr [BK] rn) (.constNat DK))) bs =
          some (bs.setReg rn .ptr [BK] ⟨fun j => (reg, i_bh * s_qk_h + (i_c * BT + (cur + 1)) * DK + (i_k * BK + j.1.val))⟩) := by
      intro bs rn reg hr
      unfold stepStmt; simp only [evalOp, hr, Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg rn .ptr [BK]); apply tile_ext; intro j
      simp only [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
      congr 1; simp only [Nat.add_mul, Nat.one_mul]; omega
    have hBody1 : stepStmts (decayForwardLoopBody gate BK DK) u0₁ = some u6₁ := by
      dsimp only [decayForwardLoopBody]
      rw [stepStmts.cons_some (s' := u1₁) (by unfold stepStmt; rw [hLd1]; rfl)]
      rw [stepStmts.cons_some (s' := u2₁) (by unfold stepStmt; unfold evalOp; simp [u1₁, u2₁, gV, BlockState.setReg])]
      rw [stepStmts.cons_some (s' := u3₁) hCum1]
      rw [stepStmts.cons_some (s' := u4₁) hSt1]
      rw [stepStmts.cons_some (s' := u5₁) (hPtrAdd u4₁ "p_g" g (by rw [hR4]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPg, pgV]))]
      rw [stepStmts.cons_some (s' := u6₁) (hPtrAdd u5₁ "p_go" g_o (by simp [u5₁, BlockState.setReg, hR4, u3₁, u2₁, u1₁, u0₁, hPgo, pgoV]))]
      exact stepStmts.nil
    have hBody2 : stepStmts (decayForwardLoopBody gate BK DK) u0₂ = some u6₂ := by
      dsimp only [decayForwardLoopBody]
      rw [stepStmts.cons_some (s' := u1₂) (by unfold stepStmt; rw [hLd2]; rfl)]
      rw [stepStmts.cons_some (s' := u2₂) (by unfold stepStmt; unfold evalOp; simp [u1₂, u2₂, gV, BlockState.setReg])]
      rw [stepStmts.cons_some (s' := u3₂) hCum2]
      rw [stepStmts.cons_some (s' := u4₂) hSt2]
      rw [stepStmts.cons_some (s' := u5₂) (hPtrAdd u4₂ "p_g" g (by rw [← hAg4.regs, hR4]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPg, pgV]))]
      rw [stepStmts.cons_some (s' := u6₂) (hPtrAdd u5₂ "p_go" g_o (by simp [u5₂, BlockState.setReg, ← hAg4.regs, hR4, u3₁, u2₁, u1₁, u0₁, hPgo, pgoV]))]
      exact stepStmts.nil
    have hAg6 : u6₁.AgreeOn (fun r o => decayForwardRead g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
        (r = g_o ∧ ∃ t l, t < cur + 1 ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
          o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) u6₂ :=
      ((agreeOn_mono hAg4 fun r o ho => by
        rcases ho with hRd | ⟨hr, t, l, htc, htB, hl, hk, ho⟩
        · exact Or.inl (Or.inl hRd)
        · by_cases hEq : t = cur
          · subst hEq; refine Or.inr ⟨⟨⟨l, hl⟩, PUnit.unit⟩, by simp [maskV, hk], ?_⟩
            exact Prod.ext hr.symm ho.symm
          · exact Or.inl (Or.inr ⟨hr, t, l, by omega, htB, hl, hk, ho⟩)).setReg _ _ _ pgV').setReg _ _ _ pgoV'
    obtain ⟨F₁, F₂, hRec1, hRec2, hRW1, hRW2, hAgF⟩ :=
      ih (cur + 1) (by omega) (by omega) u6₁ u6₂ cumV' hAg6
        (by simp [u6₁, u5₁, BlockState.setReg, hR4, u3₁, u2₁, u1₁, u0₁, hMask, maskV])
        (by simp [u6₁, u5₁, BlockState.setReg, pgV'])
        (by simp [u6₁, BlockState.setReg, pgoV'])
        (by simp [u6₁, u5₁, BlockState.setReg, hR4, u3₁])
    have hStep1 : stepForRangeIntAux "i" (cur : Int) (BT : Int) 1 (decayForwardLoopBody gate BK DK) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (by omega) (by omega)]
      simp only [u0₁] at hBody1; rw [hBody1]
      simpa [show ((cur : Int) + (1 : Nat)) = ((cur + 1 : Nat) : Int) by omega] using hRec1
    have hStep2 : stepForRangeIntAux "i" (cur : Int) (BT : Int) 1 (decayForwardLoopBody gate BK DK) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (by omega) (by omega)]
      simp only [u0₂] at hBody2; rw [hBody2]
      simpa [show ((cur : Int) + (1 : Nat)) = ((cur + 1 : Nat) : Int) by omega] using hRec2
    refine ⟨F₁, F₂, hStep1, hStep2,
      fun r o hnot => (hW1 r o hnot).trans (hRW1 r o hnot),
      fun r o hnot => (hW2 r o hnot).trans (hRW2 r o hnot), hAgF⟩

/-- Full structural `GridStructural` theorem for `decay_cumsum` `forwardKernel` (all `Storage` profiles). -/
private theorem decay_offset_inBounds {s_qk_h B H T BT BK DK G_k G_c G_bh : Nat}
    (hGbh : G_bh ≤ B * H) (hGc : G_c * BT ≤ T) (hTStride : T * DK ≤ s_qk_h)
    (idx : GridIndex ⟨[G_k, G_c, G_bh]⟩) {t l : Nat} (ht : t < BT) (hk : idx.toPids 0 * BK + l < DK) :
    idx.toPids 2 * s_qk_h + (idx.toPids 1 * BT + t) * DK + (idx.toPids 0 * BK + l) < B * H * s_qk_h := by
  have hBhLt : idx.toPids 2 < B * H := lt_of_lt_of_le (grid3_pid2_lt idx) hGbh
  have hicLt : idx.toPids 1 < G_c := grid3_pid1_lt idx
  have hRowLt : idx.toPids 1 * BT + t < T := by
    have h1 : (idx.toPids 1 + 1) * BT ≤ G_c * BT := Nat.mul_le_mul_right BT hicLt
    rw [Nat.add_mul, Nat.one_mul] at h1; omega
  have hRowS : (idx.toPids 1 * BT + t + 1) * DK ≤ T * DK := Nat.mul_le_mul_right DK hRowLt
  rw [Nat.add_mul, Nat.one_mul] at hRowS
  have hBhS : (idx.toPids 2 + 1) * s_qk_h ≤ (B * H) * s_qk_h := Nat.mul_le_mul_right s_qk_h hBhLt
  rw [Nat.add_mul, Nat.one_mul] at hBhS
  omega

/-- Row 5 (`decay_cumsum` forward): every written cell lies in `g_o` within `[0, B * H * s_qk_h)`. -/
theorem decay_cumsum_forward_foot_inBounds (g_o : RegionName)
    (s_qk_h B H T BT BK DK G_k G_c G_bh : Nat)
    (hGbh : G_bh ≤ B * H) (hGc : G_c * BT ≤ T) (hTStride : T * DK ≤ s_qk_h)
    (idx : GridIndex ⟨[G_k, G_c, G_bh]⟩) (r : RegionName) (o : Nat)
    (ha : decayForwardOwn g_o s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) (r, o)) :
    o < regionAlloc g_o (B * H * s_qk_h) r := by
  rcases ha with ⟨rfl, t, l, ht, _, hk, rfl⟩
  simp only [regionAlloc, ↓reduceIte]
  exact decay_offset_inBounds hGbh hGc hTStride idx ht hk

theorem decay_cumsum_forward_structural (gate : Storage) (g g_o : RegionName)
    (s_qk_h s_qk_t s_qk_d B H T BT BK DK : Nat) (scale : ℝ) (G_k G_c G_bh : Nat)
    (hGbh : G_bh ≤ B * H) (hGc : G_c * BT ≤ T) (hTStride : T * DK ≤ s_qk_h) (s : BlockState) :
    GridStructural (forwardKernel gate g g_o s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel
      ⟨[G_k, G_c, G_bh]⟩
      (fun idx => decayForwardOwn g_o s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => decayForwardRead g s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (regionAlloc g_o (B * H * s_qk_h)) s := by
  have hHeadStride : G_c * BT * DK ≤ s_qk_h := le_trans (Nat.mul_le_mul_right DK hGc) hTStride
  have hPreEq : (forwardKernel gate g g_o s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel.body.take 7 =
      [ .assign .int [] "i_k" (.castNatToInt (.programId 0))
      , .assign .int [] "i_c" (.castNatToInt (.programId 1))
      , .assign .int [] "i_bh" (.castNatToInt (.programId 2))
      , .assign .ptr [BK] "p_g"
          (.ptrAdd Broadcast.scalarL (.ptrBase g)
            (.castIntToNat (.add .int Broadcast.scalarL
              (.add .int Broadcast.nil
                (.add .int Broadcast.nil
                  (.mul .int Broadcast.nil (.ref .int [] "i_bh") (.castNatToInt (.constNat s_qk_h)))
                  (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "i_c") (.castNatToInt (.constNat BT))) (.castNatToInt (.constNat DK))))
                (.mul .int Broadcast.nil (.ref .int [] "i_k") (.castNatToInt (.constNat BK))))
              (.castNatToInt (.arange BK)))))
      , .assign .ptr [BK] "p_go"
          (.ptrAdd Broadcast.scalarL (.ptrBase g_o)
            (.castIntToNat (.add .int Broadcast.scalarL
              (.add .int Broadcast.nil
                (.add .int Broadcast.nil
                  (.mul .int Broadcast.nil (.ref .int [] "i_bh") (.castNatToInt (.constNat s_qk_h)))
                  (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "i_c") (.castNatToInt (.constNat BT))) (.castNatToInt (.constNat DK))))
                (.mul .int Broadcast.nil (.ref .int [] "i_k") (.castNatToInt (.constNat BK))))
              (.castNatToInt (.arange BK)))))
      , .assign .real [BK] "cum_decay" (.full [BK] (.const 0))
      , .assign .bool [BK] "mask"
          (.lt ComparableDType.int Broadcast.scalarR
            (.add .int Broadcast.scalarL (.mul .int Broadcast.nil (.ref .int [] "i_k") (.castNatToInt (.constNat BK)))
              (.castNatToInt (.arange BK)))
            (.castNatToInt (.constNat DK))) ] := by cases gate <;> rfl
  have hDropEq : (forwardKernel gate g g_o s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel.body.drop 7 =
      [ .forRangeInt "i" (.constInt 0) (.castNatToInt (.constNat BT)) (.constNat 1) (decayForwardLoopBody gate BK DK) ] := by
    cases gate <;> rfl
  let k := (forwardKernel gate g g_o s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G_k, G_c, G_bh]⟩),
      ProgramStructural k
        (decayForwardOwn g_o s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
        (decayForwardRead g s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
        (st.withGridIndex idx) := by
    intro st idx
    apply ProgramStructural.ofLockstep
    intro st₁ st₂ hAg hpids _ _ _
    let i_k := idx.toPids 0; let i_c := idx.toPids 1; let i_bh := idx.toPids 2
    have hp0 : st₁.pids 0 = i_k := by rw [hpids]; rfl
    have hp1 : st₁.pids 1 = i_c := by rw [hpids]; rfl
    have hp2 : st₁.pids 2 = i_bh := by rw [hpids]; rfl
    let pg0V : Tile .ptr [BK] := ⟨fun j => (g, i_bh * s_qk_h + (i_c * BT + 0) * DK + (i_k * BK + j.1.val))⟩
    let pgo0V : Tile .ptr [BK] := ⟨fun j => (g_o, i_bh * s_qk_h + (i_c * BT + 0) * DK + (i_k * BK + j.1.val))⟩
    let cum0V : Tile .real [BK] := ⟨fun _ => some 0⟩
    let maskV : Tile .bool [BK] := ⟨fun j => decide (i_k * BK + j.1.val < DK)⟩
    let mkInit (bs : BlockState) : BlockState :=
      ((((((bs.setReg "i_k" .int [] (Tile.scalar (i_k : Int))).setReg
        "i_c" .int [] (Tile.scalar (i_c : Int))).setReg
        "i_bh" .int [] (Tile.scalar (i_bh : Int))).setReg
        "p_g" .ptr [BK] pg0V).setReg
        "p_go" .ptr [BK] pgo0V).setReg
        "cum_decay" .real [BK] cum0V).setReg
        "mask" .bool [BK] maskV
    have hPre7 : ∀ (bs : BlockState), bs.pids 0 = i_k → bs.pids 1 = i_c → bs.pids 2 = i_bh →
        stepStmts (k.body.take 7) bs = some (mkInit bs) := by
      intro bs h0 h1 h2
      dsimp only [k]; rw [hPreEq]
      let p1 := bs.setReg "i_k" .int [] (Tile.scalar (i_k : Int))
      let p2 := p1.setReg "i_c" .int [] (Tile.scalar (i_c : Int))
      let p3 := p2.setReg "i_bh" .int [] (Tile.scalar (i_bh : Int))
      let p4 := p3.setReg "p_g" .ptr [BK] pg0V
      let p5 := p4.setReg "p_go" .ptr [BK] pgo0V
      let p6 := p5.setReg "cum_decay" .real [BK] cum0V
      let p7 := p6.setReg "mask" .bool [BK] maskV
      rw [stepStmts.cons_some (s' := p1) (by simp [stepStmt, evalOp, h0, p1])]
      rw [stepStmts.cons_some (s' := p2) (by simp [stepStmt, evalOp, h1, p2, p1])]
      rw [stepStmts.cons_some (s' := p3) (by simp [stepStmt, evalOp, h2, p3, p2, p1])]
      rw [stepStmts.cons_some (s' := p4) (by
        have hbh3 : p3.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) := by simp [p3, BlockState.setReg]
        have hc3 : p3.regs .int [] "i_c" = some (Tile.scalar (i_c : Int)) := by simp [p3, p2, BlockState.setReg]
        have hk3 : p3.regs .int [] "i_k" = some (Tile.scalar (i_k : Int)) := by simp [p3, p2, p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hbh3, hc3, hk3, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p3.setReg "p_g" .ptr [BK]); apply tile_ext; intro j
        simp only [pg0V, Tile.ptrAdd, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, Nat.zero_add, Nat.add_zero]
        congr 1; rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
          ← Int.natCast_add, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]; omega)]
      rw [stepStmts.cons_some (s' := p5) (by
        have hbh4 : p4.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) := by simp [p4, p3, BlockState.setReg]
        have hc4 : p4.regs .int [] "i_c" = some (Tile.scalar (i_c : Int)) := by simp [p4, p3, p2, BlockState.setReg]
        have hk4 : p4.regs .int [] "i_k" = some (Tile.scalar (i_k : Int)) := by simp [p4, p3, p2, p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hbh4, hc4, hk4, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p4.setReg "p_go" .ptr [BK]); apply tile_ext; intro j
        simp only [pgo0V, Tile.ptrAdd, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, Nat.zero_add, Nat.add_zero]
        congr 1; rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
          ← Int.natCast_add, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]; omega)]
      rw [stepStmts.cons_some (s' := p6) (by
        unfold stepStmt; unfold evalOp; simp [p6, cum0V])]
      rw [stepStmts.cons_some (s' := p7) (by
        have hk6 : p6.regs .int [] "i_k" = some (Tile.scalar (i_k : Int)) := by
          simp [p6, p5, p4, p3, p2, p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hk6, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p6.setReg "mask" .bool [BK]); apply tile_ext; intro j
        simp only [maskV, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, NumericDType.mul, ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
        change ((i_k : Int) * (BK : Int) + (j.1.val : Int) < (DK : Int)) ↔ (i_k * BK + j.1.val < DK)
        rw [← Int.natCast_mul]; omega)]
      exact stepStmts.nil
    let s7₁ := mkInit st₁; let s7₂ := mkInit st₂
    have hP1 := hPre7 st₁ hp0 hp1 hp2
    have hP2 := hPre7 st₂ (by rw [← hAg.pids]; exact hp0) (by rw [← hAg.pids]; exact hp1) (by rw [← hAg.pids]; exact hp2)
    have hAg7 : s7₁.AgreeOn (fun r o => decayForwardRead g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
        (r = g_o ∧ ∃ t l, t < 0 ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
          o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) s7₂ := by
      have hB : st₁.AgreeOn (fun r o => decayForwardRead g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
          (r = g_o ∧ ∃ t l, t < 0 ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
            o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) st₂ :=
        agreeOn_mono hAg fun r o ho => by
          rcases ho with h | ⟨_, t, _, ht, _⟩
          · exact h
          · omega
      exact ((((((hB.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    obtain ⟨F₁, F₂, hL1, hL2, hW1, hW2, hAgF⟩ :=
      decay_forward_loop_lockstep gate g g_o s_qk_h BT BK DK i_k i_c i_bh BT 0 (by omega) (Nat.zero_le BT)
        s7₁ s7₂ cum0V hAg7
        (by simp [s7₁, mkInit, BlockState.setReg, maskV]) (by simp [s7₁, mkInit, BlockState.setReg, pg0V])
        (by simp [s7₁, mkInit, BlockState.setReg, pgo0V]) (by simp [s7₁, mkInit, BlockState.setReg, cum0V])
    have hStitch : ∀ (bs s7 F : BlockState),
        stepStmts (k.body.take 7) bs = some s7 →
        stepForRangeIntAux "i" 0 (BT : Int) 1 (decayForwardLoopBody gate BK DK) s7 = some F →
        exec k bs = some F := by
      intro bs s7 F hp hlp
      change stepStmts k.body bs = some F
      rw [← List.take_append_drop 7 k.body, stepStmts.append_some hp]
      dsimp only [k]; rw [hDropEq]
      rw [stepStmts.cons_some (by
        rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (BT : Int)) (stepV := 1)
          (by simp) (by simp [evalOp]) (by simp)]
        exact hlp), stepStmts.nil]
    refine ⟨F₁, F₂, hStitch st₁ s7₁ F₁ hP1 hL1, hStitch st₂ s7₂ F₂ hP2 hL2,
      hW1, hW2, agreeOn_mono hAgF fun r o ho => Or.inr ho⟩
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (decay_cumsum_forward_foot_inBounds g_o s_qk_h B H T BT BK DK G_k G_c G_bh hGbh hGc hTStride)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, t1, l1, ht1, hl1, hk1, ho1⟩
    rcases h₂ with ⟨_, t2, l2, ht2, hl2, hk2, ho2⟩
    obtain ⟨hik, hic, hibh⟩ := decay_addr_injective hHeadStride
      (i₁ ⟨1, by simp⟩).isLt (i₂ ⟨1, by simp⟩).isLt ht1 ht2 hl1 hl2 hk1 hk2 (ho1.symm.trans ho2)
    exact hne (grid3_ext hik hic hibh)

/-- Per-program write footprint of `decay_cumsum` `prepareKernel` (covers both `qg` and `kg`). -/
def decayPrepareOwn (qg kg : RegionName) (s_qk_h BT BK DK i_k i_c i_bh : Nat) : WriteFootprint :=
  fun (r, o) => (r = qg ∨ r = kg) ∧ ∃ t l, t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
    o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l)

/-- Tight per-program read domain of `decay_cumsum` `prepareKernel` (masked `q, k, g` slices plus
the unmasked `last_decay` slice at `i_c * BT + BT - 1` across all `BK` lanes). -/
def decayPrepareRead (q k g : RegionName) (s_qk_h BT BK DK i_k i_c i_bh : Nat) : RegionName × Nat → Prop :=
  fun (r, o) =>
    (((r = q ∨ r = k) ∨ r = g) ∧ ∃ t l, t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
      o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l)) ∨
    (r = g ∧ ∃ l, l < BK ∧ o = i_bh * s_qk_h + (i_c * BT + BT - 1) * DK + (i_k * BK + l))

private def decayPrepareLoopBody (source gate : Storage) (BK DK : Nat) (scale : ℝ) : List Stmt :=
  [ .assign (storageDType source).toTileDType [BK] "_q"
      (.load (storageDType source).toTileDType (.ptr (.ref .ptr [BK] "p_q"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp source BK)))
  , .assign (storageDType source).toTileDType [BK] "_k"
      (.load (storageDType source).toTileDType (.ptr (.ref .ptr [BK] "p_k"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp source BK)))
  , .assign (storageDType gate).toTileDType [BK] "__veritile_load_0"
      (.load (storageDType gate).toTileDType (.ptr (.ref .ptr [BK] "p_g"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp gate BK)))
  , .assign .real [BK] "_g" (.castFloat (storageDType gate) .real (.ref (storageDType gate).toTileDType [BK] "__veritile_load_0"))
  , .assign .real [BK] "_q"
      (.mul .real Broadcast.nil.consSame (toRealOp source BK "_q")
        (.mul .real Broadcast.scalarR (.exp2 (.ref .real [BK] "_g")) (.const scale)))
  , .assign .real [BK] "_k"
      (.mul .real Broadcast.nil.consSame (toRealOp source BK "_k")
        (.exp2 (.sub .real Broadcast.nil.consSame (toRealOp gate BK "last_decay") (.ref .real [BK] "_g"))))
  , .store (storageDType source).toTileDType [BK] (.ptr (.ref .ptr [BK] "p_kg"))
      (storeCastOp source BK "_k") (.mask (.ref .bool [BK] "mask"))
  , .store (storageDType source).toTileDType [BK] (.ptr (.ref .ptr [BK] "p_qg"))
      (storeCastOp source BK "_q") (.mask (.ref .bool [BK] "mask"))
  , .assign .ptr [BK] "p_q" (.ptrAdd Broadcast.scalarR (.ref .ptr [BK] "p_q") (.constNat DK))
  , .assign .ptr [BK] "p_g" (.ptrAdd Broadcast.scalarR (.ref .ptr [BK] "p_g") (.constNat DK))
  , .assign .ptr [BK] "p_k" (.ptrAdd Broadcast.scalarR (.ref .ptr [BK] "p_k") (.constNat DK))
  , .assign .ptr [BK] "p_kg" (.ptrAdd Broadcast.scalarR (.ref .ptr [BK] "p_kg") (.constNat DK))
  , .assign .ptr [BK] "p_qg" (.ptrAdd Broadcast.scalarR (.ref .ptr [BK] "p_qg") (.constNat DK)) ]

private theorem decay_prepare_loop_lockstep (source gate : Storage) (q k g qg kg : RegionName)
    (s_qk_h BT BK DK : Nat) (scale : ℝ) (i_k i_c i_bh : Nat)
    (lastV : Tile (storageDType gate).toTileDType [BK]) :
    ∀ (rem : Nat) (cur : Nat), rem = BT - cur → cur ≤ BT →
      ∀ (s₁ s₂ : BlockState),
        let maskV : Tile .bool [BK] := ⟨fun j => decide (i_k * BK + j.1.val < DK)⟩
        let mkP (reg : RegionName) : Tile .ptr [BK] :=
          ⟨fun j => (reg, i_bh * s_qk_h + (i_c * BT + cur) * DK + (i_k * BK + j.1.val))⟩
        s₁.AgreeOn (fun r o => decayPrepareRead q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
          ((r = qg ∨ r = kg) ∧ ∃ t l, t < cur ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
            o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) s₂ →
        s₁.regs .bool [BK] "mask" = some maskV →
        s₁.regs (storageDType gate).toTileDType [BK] "last_decay" = some lastV →
        s₁.regs .ptr [BK] "p_q" = some (mkP q) →
        s₁.regs .ptr [BK] "p_g" = some (mkP g) →
        s₁.regs .ptr [BK] "p_k" = some (mkP k) →
        s₁.regs .ptr [BK] "p_qg" = some (mkP qg) →
        s₁.regs .ptr [BK] "p_kg" = some (mkP kg) →
        ∃ F₁ F₂,
          stepForRangeIntAux "i" (cur : Int) (BT : Int) 1 (decayPrepareLoopBody source gate BK DK scale) s₁ = some F₁ ∧
          stepForRangeIntAux "i" (cur : Int) (BT : Int) 1 (decayPrepareLoopBody source gate BK DK scale) s₂ = some F₂ ∧
          BlockState.WriteWithin (decayPrepareOwn qg kg s_qk_h BT BK DK i_k i_c i_bh) s₁ F₁ ∧
          BlockState.WriteWithin (decayPrepareOwn qg kg s_qk_h BT BK DK i_k i_c i_bh) s₂ F₂ ∧
          F₁.AgreeOn (fun r o => decayPrepareRead q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
            decayPrepareOwn qg kg s_qk_h BT BK DK i_k i_c i_bh (r, o)) F₂ := by
  intro rem
  induction rem with
  | zero =>
    intro cur hrem hle s₁ s₂ maskV mkP hAg _ _ _ _ _ _ _
    have hEq : cur = BT := by omega
    subst hEq
    refine ⟨s₁, s₂, stepForRangeIntAux_ge Nat.one_ne_zero (le_refl _), stepForRangeIntAux_ge Nat.one_ne_zero (le_refl _),
      fun _ _ _ => rfl, fun _ _ _ => rfl, agreeOn_mono hAg fun r o ho => ?_⟩
    rcases ho with hRd | ⟨hr, t, l, ht, hl, hk, ho⟩
    · exact Or.inl hRd
    · exact Or.inr ⟨hr, t, l, ht, ht, hl, hk, ho⟩
  | succ rem ih =>
    intro cur hrem hle s₁ s₂ maskV mkP hAg hMask hLast hPq hPg hPk hPqg hPkg
    have hLt : cur < BT := by omega
    let u0₁ := s₁.setReg "i" .int [] (Tile.scalar (cur : Int))
    let u0₂ := s₂.setReg "i" .int [] (Tile.scalar (cur : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg "i" .int [] (Tile.scalar (cur : Int))
    -- 0: load _q
    obtain ⟨othS, hOthS1, hOthS2⟩ := evalOp_zeroOtherOp_eq source BK u0₁ u0₂
    obtain ⟨qV, hQ1, hQ2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_q") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp source BK) (pad := .zero)
      (pv := mkP q) (mv := maskV) (ov := othS)
      (by simp [u0₁, BlockState.setReg, hPq]) (by rw [evalOp_ref, ← hAg0.regs]; simp [u0₁, BlockState.setReg, hPq])
      (by simp [u0₁, BlockState.setReg, hMask]) (by rw [evalOp_ref, ← hAg0.regs]; simp [u0₁, BlockState.setReg, hMask])
      hOthS1 hOthS2
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg0.mem (Or.inl (Or.inl ⟨Or.inl (Or.inl rfl), cur, j.1.val, hLt, j.1.isLt, hk, rfl⟩)))
    let u1₁ := u0₁.setReg "_q" (storageDType source).toTileDType [BK] qV
    let u1₂ := u0₂.setReg "_q" (storageDType source).toTileDType [BK] qV
    have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg _ _ _ qV
    -- 1: load _k
    obtain ⟨othS', hOthS1', hOthS2'⟩ := evalOp_zeroOtherOp_eq source BK u1₁ u1₂
    obtain ⟨kV, hK1, hK2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_k") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp source BK) (pad := .zero)
      (pv := mkP k) (mv := maskV) (ov := othS')
      (by simp [u1₁, u0₁, BlockState.setReg, hPk]) (by rw [evalOp_ref, ← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, hPk])
      (by simp [u1₁, u0₁, BlockState.setReg, hMask]) (by rw [evalOp_ref, ← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, hMask])
      hOthS1' hOthS2'
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg1.mem (Or.inl (Or.inl ⟨Or.inl (Or.inr rfl), cur, j.1.val, hLt, j.1.isLt, hk, rfl⟩)))
    let u2₁ := u1₁.setReg "_k" (storageDType source).toTileDType [BK] kV
    let u2₂ := u1₂.setReg "_k" (storageDType source).toTileDType [BK] kV
    have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg _ _ _ kV
    -- 2: load __veritile_load_0
    obtain ⟨othG, hOthG1, hOthG2⟩ := evalOp_zeroOtherOp_eq gate BK u2₁ u2₂
    obtain ⟨gLdV, hG1, hG2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType gate).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_g") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp gate BK) (pad := .zero)
      (pv := mkP g) (mv := maskV) (ov := othG)
      (by simp [u2₁, u1₁, u0₁, BlockState.setReg, hPg]) (by rw [evalOp_ref, ← hAg2.regs]; simp [u2₁, u1₁, u0₁, BlockState.setReg, hPg])
      (by simp [u2₁, u1₁, u0₁, BlockState.setReg, hMask]) (by rw [evalOp_ref, ← hAg2.regs]; simp [u2₁, u1₁, u0₁, BlockState.setReg, hMask])
      hOthG1 hOthG2
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg2.mem (Or.inl (Or.inl ⟨Or.inr rfl, cur, j.1.val, hLt, j.1.isLt, hk, rfl⟩)))
    let u3₁ := u2₁.setReg "__veritile_load_0" (storageDType gate).toTileDType [BK] gLdV
    let u3₂ := u2₂.setReg "__veritile_load_0" (storageDType gate).toTileDType [BK] gLdV
    have hAg3 : u3₁.AgreeOn _ u3₂ := hAg2.setReg _ _ _ gLdV
    -- 3: _g = castFloat __veritile_load_0
    let gV : Tile .real [BK] := ⟨fun j => FloatDType.cast (storageDType gate) .real (gLdV.data j)⟩
    let u4₁ := u3₁.setReg "_g" .real [BK] gV
    let u4₂ := u3₂.setReg "_g" .real [BK] gV
    have hAg4 : u4₁.AgreeOn _ u4₂ := hAg3.setReg _ _ _ gV
    -- 4: _q = toReal _q * (exp2 _g * scale)
    obtain ⟨qV', hQr1, hQr2, hAg5⟩ := stepStmt_assign_opaque_agree (d := .real) "_q"
      (.mul .real Broadcast.nil.consSame (toRealOp source BK "_q")
        (.mul .real Broadcast.scalarR (.exp2 (.ref .real [BK] "_g")) (.const scale)))
      hAg4
      (evalOp_ex_mul
        (evalOp_toRealOp_ex source BK "_q" qV (by simp [u4₁, u3₁, u2₁, u1₁, BlockState.setReg]))
        (evalOp_ex_mul (evalOp_ex_exp2 ⟨gV, by simp [u4₁, BlockState.setReg]⟩) evalOp_ex_const))
      (safeAt_mul_intro (safeAt_toRealOp source BK "_q" u4₁) (by solve_safeAt))
    let u5₁ := u4₁.setReg "_q" .real [BK] qV'
    let u5₂ := u4₂.setReg "_q" .real [BK] qV'
    have hAg5' : u5₁.AgreeOn _ u5₂ := hAg5
    -- 5: _k = toReal _k * exp2 (toReal last_decay - _g)
    obtain ⟨kV', hKr1, hKr2, hAg6⟩ := stepStmt_assign_opaque_agree (d := .real) "_k"
      (.mul .real Broadcast.nil.consSame (toRealOp source BK "_k")
        (.exp2 (.sub .real Broadcast.nil.consSame (toRealOp gate BK "last_decay") (.ref .real [BK] "_g"))))
      hAg5'
      (evalOp_ex_mul
        (evalOp_toRealOp_ex source BK "_k" kV (by simp [u5₁, u4₁, u3₁, u2₁, BlockState.setReg]))
        (evalOp_ex_exp2 (evalOp_ex_sub
          (evalOp_toRealOp_ex gate BK "last_decay" lastV (by simp [u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hLast]))
          ⟨gV, by simp [u5₁, u4₁, BlockState.setReg]⟩)))
      (safeAt_mul_intro (safeAt_toRealOp source BK "_k" u5₁)
        (safeAt_exp2_intro (safeAt_sub_intro (safeAt_toRealOp gate BK "last_decay" u5₁) (by solve_safeAt))))
    let u6₁ := u5₁.setReg "_k" .real [BK] kV'
    let u6₂ := u5₂.setReg "_k" .real [BK] kV'
    have hAg6' : u6₁.AgreeOn _ u6₂ := hAg6
    -- 6: store p_kg
    obtain ⟨kSv, hKSv1, hKSv2⟩ := evalOp_storeCastOp_agree source BK "_k"
      (u₁ := u6₁) (u₂ := u6₂) (v := kV')
      (by simp [u6₁, BlockState.setReg]) (by rw [← hAg6'.regs]; simp [u6₁, BlockState.setReg])
    obtain ⟨u7₁, u7₂, hStK1, hStK2, hWK1, hWK2, hR7, hAg7⟩ := stepStmt_store_ptr_mask_agree
      (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_kg") (val := storeCastOp source BK "_k") (m := .ref .bool [BK] "mask")
      (pv := mkP kg) (vv := kSv) (mv := maskV)
      (own := decayPrepareOwn qg kg s_qk_h BT BK DK i_k i_c i_bh) hAg6' hKSv1 hKSv2
      (by simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hMask])
      (by rw [evalOp_ref, ← hAg6'.regs]; simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hMask])
      (by simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPkg])
      (by rw [evalOp_ref, ← hAg6'.regs]; simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPkg])
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact ⟨Or.inr rfl, cur, j.1.val, hLt, j.1.isLt, hk, rfl⟩)
    -- 7: store p_qg
    obtain ⟨qSv, hQSv1, hQSv2⟩ := evalOp_storeCastOp_agree source BK "_q"
      (u₁ := u7₁) (u₂ := u7₂) (v := qV')
      (by rw [hR7]; simp [u6₁, u5₁, BlockState.setReg])
      (by rw [← hAg7.regs, hR7]; simp [u6₁, u5₁, BlockState.setReg])
    obtain ⟨u8₁, u8₂, hStQ1, hStQ2, hWQ1, hWQ2, hR8, hAg8⟩ := stepStmt_store_ptr_mask_agree
      (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_qg") (val := storeCastOp source BK "_q") (m := .ref .bool [BK] "mask")
      (pv := mkP qg) (vv := qSv) (mv := maskV)
      (own := decayPrepareOwn qg kg s_qk_h BT BK DK i_k i_c i_bh) hAg7 hQSv1 hQSv2
      (by rw [evalOp_ref, hR7]; simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hMask])
      (by rw [evalOp_ref, ← hAg7.regs, hR7]; simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hMask])
      (by rw [evalOp_ref, hR7]; simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPqg])
      (by rw [evalOp_ref, ← hAg7.regs, hR7]; simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPqg])
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact ⟨Or.inl rfl, cur, j.1.val, hLt, j.1.isLt, hk, rfl⟩)
    -- 8..12: 5 ptr += DK
    let mkP' (reg : RegionName) : Tile .ptr [BK] :=
      ⟨fun j => (reg, i_bh * s_qk_h + (i_c * BT + (cur + 1)) * DK + (i_k * BK + j.1.val))⟩
    let adv (bs : BlockState) : BlockState :=
      ((((bs.setReg "p_q" .ptr [BK] (mkP' q)).setReg "p_g" .ptr [BK] (mkP' g)).setReg
        "p_k" .ptr [BK] (mkP' k)).setReg "p_kg" .ptr [BK] (mkP' kg)).setReg "p_qg" .ptr [BK] (mkP' qg)
    have hPtrAdd : ∀ (bs : BlockState) (rn : RegName) (reg : RegionName),
        bs.regs .ptr [BK] rn = some (mkP reg) →
        stepStmt (.assign .ptr [BK] rn (.ptrAdd Broadcast.scalarR (.ref .ptr [BK] rn) (.constNat DK))) bs =
          some (bs.setReg rn .ptr [BK] (mkP' reg)) := by
      intro bs rn reg hr
      unfold stepStmt; simp only [evalOp, hr, Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg rn .ptr [BK]); apply tile_ext; intro j
      simp only [mkP, mkP', Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
      congr 1; simp only [Nat.add_mul, Nat.one_mul]; omega
    let u9₁ := adv u8₁; let u9₂ := adv u8₂
    have hBody1 : stepStmts (decayPrepareLoopBody source gate BK DK scale) u0₁ = some u9₁ := by
      dsimp only [decayPrepareLoopBody]
      rw [stepStmts.cons_some (s' := u1₁) (by unfold stepStmt; rw [hQ1]; rfl)]
      rw [stepStmts.cons_some (s' := u2₁) (by unfold stepStmt; rw [hK1]; rfl)]
      rw [stepStmts.cons_some (s' := u3₁) (by unfold stepStmt; rw [hG1]; rfl)]
      rw [stepStmts.cons_some (s' := u4₁) (by unfold stepStmt; unfold evalOp; simp [u3₁, u4₁, gV, BlockState.setReg])]
      rw [stepStmts.cons_some (s' := u5₁) hQr1]
      rw [stepStmts.cons_some (s' := u6₁) hKr1]
      rw [stepStmts.cons_some (s' := u7₁) hStK1]
      rw [stepStmts.cons_some (s' := u8₁) hStQ1]
      rw [stepStmts.cons_some (hPtrAdd u8₁ "p_q" q (by rw [hR8, hR7]; simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPq]))]
      rw [stepStmts.cons_some (hPtrAdd _ "p_g" g (by simp [BlockState.setReg, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hPg]))]
      rw [stepStmts.cons_some (hPtrAdd _ "p_k" k (by simp [BlockState.setReg, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hPk]))]
      rw [stepStmts.cons_some (hPtrAdd _ "p_kg" kg (by simp [BlockState.setReg, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hPkg]))]
      rw [stepStmts.cons_some (hPtrAdd _ "p_qg" qg (by simp [BlockState.setReg, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hPqg]))]
      exact stepStmts.nil
    have hBody2 : stepStmts (decayPrepareLoopBody source gate BK DK scale) u0₂ = some u9₂ := by
      dsimp only [decayPrepareLoopBody]
      rw [stepStmts.cons_some (s' := u1₂) (by unfold stepStmt; rw [hQ2]; rfl)]
      rw [stepStmts.cons_some (s' := u2₂) (by unfold stepStmt; rw [hK2]; rfl)]
      rw [stepStmts.cons_some (s' := u3₂) (by unfold stepStmt; rw [hG2]; rfl)]
      rw [stepStmts.cons_some (s' := u4₂) (by unfold stepStmt; unfold evalOp; simp [u3₂, u4₂, gV, BlockState.setReg])]
      rw [stepStmts.cons_some (s' := u5₂) hQr2]
      rw [stepStmts.cons_some (s' := u6₂) hKr2]
      rw [stepStmts.cons_some (s' := u7₂) hStK2]
      rw [stepStmts.cons_some (s' := u8₂) hStQ2]
      rw [stepStmts.cons_some (hPtrAdd u8₂ "p_q" q (by rw [← hAg8.regs, hR8, hR7]; simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPq]))]
      rw [stepStmts.cons_some (hPtrAdd _ "p_g" g (by simp [BlockState.setReg, ← hAg8.regs, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hPg]))]
      rw [stepStmts.cons_some (hPtrAdd _ "p_k" k (by simp [BlockState.setReg, ← hAg8.regs, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hPk]))]
      rw [stepStmts.cons_some (hPtrAdd _ "p_kg" kg (by simp [BlockState.setReg, ← hAg8.regs, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hPkg]))]
      rw [stepStmts.cons_some (hPtrAdd _ "p_qg" qg (by simp [BlockState.setReg, ← hAg8.regs, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hPqg]))]
      exact stepStmts.nil
    have hAg9 : u9₁.AgreeOn (fun r o => decayPrepareRead q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
        ((r = qg ∨ r = kg) ∧ ∃ t l, t < cur + 1 ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
          o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) u9₂ :=
      (((((agreeOn_mono hAg8 fun r o ho => by
        rcases ho with hRd | ⟨hr, t, l, htc, htB, hl, hk, ho⟩
        · exact Or.inl (Or.inl (Or.inl hRd))
        · by_cases hEq : t = cur
          · subst hEq
            rcases hr with rfl | rfl
            · exact Or.inr ⟨⟨⟨l, hl⟩, PUnit.unit⟩, by simp [maskV, hk], Prod.ext rfl ho.symm⟩
            · exact Or.inl (Or.inr ⟨⟨⟨l, hl⟩, PUnit.unit⟩, by simp [maskV, hk], Prod.ext rfl ho.symm⟩)
          · exact Or.inl (Or.inl (Or.inr ⟨hr, t, l, by omega, htB, hl, hk, ho⟩))).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    obtain ⟨F₁, F₂, hRec1, hRec2, hRW1, hRW2, hAgF⟩ :=
      ih (cur + 1) (by omega) (by omega) u9₁ u9₂ hAg9
        (by simp [u9₁, adv, BlockState.setReg, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hMask, maskV])
        (by simp [u9₁, adv, BlockState.setReg, hR8, hR7, u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hLast])
        (by simp [u9₁, adv, BlockState.setReg, mkP']) (by simp [u9₁, adv, BlockState.setReg, mkP'])
        (by simp [u9₁, adv, BlockState.setReg, mkP']) (by simp [u9₁, adv, BlockState.setReg, mkP'])
        (by simp [u9₁, adv, BlockState.setReg, mkP'])
    have hStep1 : stepForRangeIntAux "i" (cur : Int) (BT : Int) 1 (decayPrepareLoopBody source gate BK DK scale) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (by omega) (by omega)]
      simp only [u0₁] at hBody1; rw [hBody1]
      simpa [show ((cur : Int) + (1 : Nat)) = ((cur + 1 : Nat) : Int) by omega] using hRec1
    have hStep2 : stepForRangeIntAux "i" (cur : Int) (BT : Int) 1 (decayPrepareLoopBody source gate BK DK scale) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (by omega) (by omega)]
      simp only [u0₂] at hBody2; rw [hBody2]
      simpa [show ((cur : Int) + (1 : Nat)) = ((cur + 1 : Nat) : Int) by omega] using hRec2
    refine ⟨F₁, F₂, hStep1, hStep2,
      fun r o hnot => (hWK1 r o hnot).trans ((hWQ1 r o hnot).trans (hRW1 r o hnot)),
      fun r o hnot => (hWK2 r o hnot).trans ((hWQ2 r o hnot).trans (hRW2 r o hnot)), hAgF⟩

/-- Row 5 (`decay_cumsum` prepare): every written cell lies in `qg` or `kg` within `[0, B * H * s_qk_h)`. -/
theorem decay_cumsum_prepare_foot_inBounds (qg kg : RegionName)
    (s_qk_h B H T BT BK DK G_k G_c G_bh : Nat)
    (hGbh : G_bh ≤ B * H) (hGc : G_c * BT ≤ T) (hTStride : T * DK ≤ s_qk_h)
    (idx : GridIndex ⟨[G_k, G_c, G_bh]⟩) (r : RegionName) (o : Nat)
    (ha : decayPrepareOwn qg kg s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) (r, o)) :
    o < regionAlloc2 qg kg (B * H * s_qk_h) r := by
  rcases ha with ⟨hr, t, l, ht, _, hk, rfl⟩
  simp only [regionAlloc2, hr, ↓reduceIte]
  exact decay_offset_inBounds hGbh hGc hTStride idx ht hk

/-- Full structural `GridStructural` theorem for `decay_cumsum` `prepareKernel` (all `(source, gate)` profiles). -/
theorem decay_cumsum_prepare_structural (source gate : Storage) (q k g qg kg : RegionName)
    (s_qk_h s_qk_t s_qk_d B H T BT BK DK : Nat) (scale : ℝ) (G_k G_c G_bh : Nat)
    (hBT : 0 < BT) (hGbh : G_bh ≤ B * H) (hGc : G_c * BT ≤ T) (hTStride : T * DK ≤ s_qk_h) (s : BlockState) :
    GridStructural (prepareKernel source gate q k g qg kg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel
      ⟨[G_k, G_c, G_bh]⟩
      (fun idx => decayPrepareOwn qg kg s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => decayPrepareRead q k g s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (regionAlloc2 qg kg (B * H * s_qk_h)) s := by
  have hHeadStride : G_c * BT * DK ≤ s_qk_h := le_trans (Nat.mul_le_mul_right DK hGc) hTStride
  let ptrInit (reg : RegionName) : Op .ptr [BK] :=
    .ptrAdd Broadcast.scalarL (.ptrBase reg)
      (.castIntToNat (.add .int Broadcast.scalarL
        (.add .int Broadcast.nil
          (.add .int Broadcast.nil
            (.mul .int Broadcast.nil (.ref .int [] "i_bh") (.castNatToInt (.constNat s_qk_h)))
            (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "i_c") (.castNatToInt (.constNat BT))) (.castNatToInt (.constNat DK))))
          (.mul .int Broadcast.nil (.ref .int [] "i_k") (.castNatToInt (.constNat BK))))
        (.castNatToInt (.arange BK))))
  let lastOffOp : Op .nat [BK] :=
    .castIntToNat (.add .int Broadcast.scalarL
      (.add .int Broadcast.nil
        (.add .int Broadcast.nil
          (.mul .int Broadcast.nil (.ref .int [] "i_bh") (.castNatToInt (.constNat s_qk_h)))
          (.mul .int Broadcast.nil
            (.sub .int Broadcast.nil
              (.add .int Broadcast.nil
                (.mul .int Broadcast.nil (.ref .int [] "i_c") (.castNatToInt (.constNat BT)))
                (.castNatToInt (.constNat BT)))
              (.constInt 1))
            (.castNatToInt (.constNat DK))))
        (.mul .int Broadcast.nil (.ref .int [] "i_k") (.castNatToInt (.constNat BK))))
      (.castNatToInt (.arange BK)))
  have hPreEq : (prepareKernel source gate q k g qg kg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel.body.take 9 =
      [ .assign .int [] "i_k" (.castNatToInt (.programId 0))
      , .assign .int [] "i_c" (.castNatToInt (.programId 1))
      , .assign .int [] "i_bh" (.castNatToInt (.programId 2))
      , .assign .ptr [BK] "p_q" (ptrInit q)
      , .assign .ptr [BK] "p_g" (ptrInit g)
      , .assign .ptr [BK] "p_k" (ptrInit k)
      , .assign .ptr [BK] "p_qg" (ptrInit qg)
      , .assign .ptr [BK] "p_kg" (ptrInit kg)
      , .assign .bool [BK] "mask"
          (.lt ComparableDType.int Broadcast.scalarR
            (.add .int Broadcast.scalarL (.mul .int Broadcast.nil (.ref .int [] "i_k") (.castNatToInt (.constNat BK)))
              (.castNatToInt (.arange BK)))
            (.castNatToInt (.constNat DK))) ] := by cases source <;> cases gate <;> rfl
  have hDropEq : (prepareKernel source gate q k g qg kg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel.body.drop 9 =
      [ .assign (storageDType gate).toTileDType [BK] "last_decay"
          (.load (storageDType gate).toTileDType (.region (Region.cast g) lastOffOp) .none)
      , .forRangeInt "i" (.constInt 0) (.castNatToInt (.constNat BT)) (.constNat 1)
          (decayPrepareLoopBody source gate BK DK scale) ] := by cases source <;> cases gate <;> rfl
  let kn := (prepareKernel source gate q k g qg kg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G_k, G_c, G_bh]⟩),
      ProgramStructural kn
        (decayPrepareOwn qg kg s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
        (decayPrepareRead q k g s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
        (st.withGridIndex idx) := by
    intro st idx
    apply ProgramStructural.ofLockstep
    intro st₁ st₂ hAg hpids _ _ _
    let i_k := idx.toPids 0; let i_c := idx.toPids 1; let i_bh := idx.toPids 2
    have hp0 : st₁.pids 0 = i_k := by rw [hpids]; rfl
    have hp1 : st₁.pids 1 = i_c := by rw [hpids]; rfl
    have hp2 : st₁.pids 2 = i_bh := by rw [hpids]; rfl
    let mkP0 (reg : RegionName) : Tile .ptr [BK] :=
      ⟨fun j => (reg, i_bh * s_qk_h + (i_c * BT + 0) * DK + (i_k * BK + j.1.val))⟩
    let maskV : Tile .bool [BK] := ⟨fun j => decide (i_k * BK + j.1.val < DK)⟩
    let mkInit9 (bs : BlockState) : BlockState :=
      ((((((((bs.setReg "i_k" .int [] (Tile.scalar (i_k : Int))).setReg
        "i_c" .int [] (Tile.scalar (i_c : Int))).setReg
        "i_bh" .int [] (Tile.scalar (i_bh : Int))).setReg
        "p_q" .ptr [BK] (mkP0 q)).setReg
        "p_g" .ptr [BK] (mkP0 g)).setReg
        "p_k" .ptr [BK] (mkP0 k)).setReg
        "p_qg" .ptr [BK] (mkP0 qg)).setReg
        "p_kg" .ptr [BK] (mkP0 kg)).setReg
        "mask" .bool [BK] maskV
    have hPtrStep : ∀ (bs : BlockState) (rn : RegName) (reg : RegionName),
        bs.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) →
        bs.regs .int [] "i_c" = some (Tile.scalar (i_c : Int)) →
        bs.regs .int [] "i_k" = some (Tile.scalar (i_k : Int)) →
        stepStmt (.assign .ptr [BK] rn (ptrInit reg)) bs = some (bs.setReg rn .ptr [BK] (mkP0 reg)) := by
      intro bs rn reg hbh hc hk
      unfold stepStmt; dsimp only [ptrInit]
      simp only [evalOp, hbh, hc, hk, Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg rn .ptr [BK]); apply tile_ext; intro j
      simp only [mkP0, Tile.ptrAdd, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
        NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, Nat.zero_add, Nat.add_zero]
      congr 1; rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
        ← Int.natCast_add, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]; omega
    have hPre9 : ∀ (bs : BlockState), bs.pids 0 = i_k → bs.pids 1 = i_c → bs.pids 2 = i_bh →
        stepStmts (kn.body.take 9) bs = some (mkInit9 bs) := by
      intro bs h0 h1 h2
      dsimp only [kn]; rw [hPreEq]
      let p1 := bs.setReg "i_k" .int [] (Tile.scalar (i_k : Int))
      let p2 := p1.setReg "i_c" .int [] (Tile.scalar (i_c : Int))
      let p3 := p2.setReg "i_bh" .int [] (Tile.scalar (i_bh : Int))
      let p4 := p3.setReg "p_q" .ptr [BK] (mkP0 q)
      let p5 := p4.setReg "p_g" .ptr [BK] (mkP0 g)
      let p6 := p5.setReg "p_k" .ptr [BK] (mkP0 k)
      let p7 := p6.setReg "p_qg" .ptr [BK] (mkP0 qg)
      let p8 := p7.setReg "p_kg" .ptr [BK] (mkP0 kg)
      let p9 := p8.setReg "mask" .bool [BK] maskV
      rw [stepStmts.cons_some (s' := p1) (by simp [stepStmt, evalOp, h0, p1])]
      rw [stepStmts.cons_some (s' := p2) (by simp [stepStmt, evalOp, h1, p2, p1])]
      rw [stepStmts.cons_some (s' := p3) (by simp [stepStmt, evalOp, h2, p3, p2, p1])]
      rw [stepStmts.cons_some (s' := p4) (hPtrStep p3 "p_q" q (by simp [p3, BlockState.setReg]) (by simp [p3, p2, BlockState.setReg]) (by simp [p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p5) (hPtrStep p4 "p_g" g (by simp [p4, p3, BlockState.setReg]) (by simp [p4, p3, p2, BlockState.setReg]) (by simp [p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p6) (hPtrStep p5 "p_k" k (by simp [p5, p4, p3, BlockState.setReg]) (by simp [p5, p4, p3, p2, BlockState.setReg]) (by simp [p5, p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p7) (hPtrStep p6 "p_qg" qg (by simp [p6, p5, p4, p3, BlockState.setReg]) (by simp [p6, p5, p4, p3, p2, BlockState.setReg]) (by simp [p6, p5, p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p8) (hPtrStep p7 "p_kg" kg (by simp [p7, p6, p5, p4, p3, BlockState.setReg]) (by simp [p7, p6, p5, p4, p3, p2, BlockState.setReg]) (by simp [p7, p6, p5, p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p9) (by
        have hik8 : p8.regs .int [] "i_k" = some (Tile.scalar (i_k : Int)) := by simp [p8, p7, p6, p5, p4, p3, p2, p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hik8, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p8.setReg "mask" .bool [BK]); apply tile_ext; intro j
        simp only [maskV, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, NumericDType.mul, ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
        change ((i_k : Int) * (BK : Int) + (j.1.val : Int) < (DK : Int)) ↔ (i_k * BK + j.1.val < DK)
        rw [← Int.natCast_mul]; omega)]
      exact stepStmts.nil
    let s9₁ := mkInit9 st₁; let s9₂ := mkInit9 st₂
    have hP1 := hPre9 st₁ hp0 hp1 hp2
    have hP2 := hPre9 st₂ (by rw [← hAg.pids]; exact hp0) (by rw [← hAg.pids]; exact hp1) (by rw [← hAg.pids]; exact hp2)
    have hAg9 : s9₁.AgreeOn (fun r o => decayPrepareRead q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
        ((r = qg ∨ r = kg) ∧ ∃ t l, t < 0 ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
          o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) s9₂ := by
      have hB : st₁.AgreeOn (fun r o => decayPrepareRead q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
          ((r = qg ∨ r = kg) ∧ ∃ t l, t < 0 ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
            o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) st₂ :=
        agreeOn_mono hAg fun r o ho => by
          rcases ho with h | ⟨_, t, _, ht, _⟩
          · exact h
          · omega
      exact ((((((((hB.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    let lastOffV : Tile .nat [BK] :=
      ⟨fun j => i_bh * s_qk_h + (i_c * BT + BT - 1) * DK + (i_k * BK + j.1.val)⟩
    have hLastOff : ∀ bs : BlockState,
        bs.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) →
        bs.regs .int [] "i_c" = some (Tile.scalar (i_c : Int)) →
        bs.regs .int [] "i_k" = some (Tile.scalar (i_k : Int)) →
        evalOp lastOffOp bs = some lastOffV := by
      intro bs hbh hc hk
      dsimp only [lastOffOp]
      simp only [evalOp, hbh, hc, hk, Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro j
      simp only [lastOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
        NumericDType.add, NumericDType.sub, NumericDType.mul, Int.ofNat_eq_natCast]
      have hSub : ((i_c : Int) * (BT : Int) + (BT : Int) - 1) = (((i_c * BT + BT - 1 : Nat) : Int)) := by
        rw [← Int.natCast_mul]; generalize i_c * BT = x; omega
      rw [hSub, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
        ← Int.natCast_add, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]; ring
    obtain ⟨lastV, hLast1, hLast2⟩ := evalOp_load_region_none_agree (dt := (storageDType gate).toTileDType) (sh := [BK])
      (reg := Region.cast g) (off := lastOffOp) (ov := lastOffV)
      (hLastOff s9₁ (by simp [s9₁, mkInit9, BlockState.setReg]) (by simp [s9₁, mkInit9, BlockState.setReg]) (by simp [s9₁, mkInit9, BlockState.setReg]))
      (hLastOff s9₂ (by simp [s9₂, mkInit9, BlockState.setReg]) (by simp [s9₂, mkInit9, BlockState.setReg]) (by simp [s9₂, mkInit9, BlockState.setReg]))
      (fun j => hAg9.mem (Or.inl (Or.inr ⟨rfl, j.1.val, j.1.isLt, rfl⟩)))
    let s10₁ := s9₁.setReg "last_decay" (storageDType gate).toTileDType [BK] lastV
    let s10₂ := s9₂.setReg "last_decay" (storageDType gate).toTileDType [BK] lastV
    have hAg10 : s10₁.AgreeOn _ s10₂ := hAg9.setReg _ _ _ lastV
    obtain ⟨F₁, F₂, hL1, hL2, hW1, hW2, hAgF⟩ :=
      decay_prepare_loop_lockstep source gate q k g qg kg s_qk_h BT BK DK scale i_k i_c i_bh lastV
        BT 0 (by omega) (Nat.zero_le BT) s10₁ s10₂ hAg10
        (by simp [s10₁, s9₁, mkInit9, BlockState.setReg, maskV]) (by simp [s10₁, BlockState.setReg])
        (by simp [s10₁, s9₁, mkInit9, BlockState.setReg, mkP0]) (by simp [s10₁, s9₁, mkInit9, BlockState.setReg, mkP0])
        (by simp [s10₁, s9₁, mkInit9, BlockState.setReg, mkP0]) (by simp [s10₁, s9₁, mkInit9, BlockState.setReg, mkP0])
        (by simp [s10₁, s9₁, mkInit9, BlockState.setReg, mkP0])
    have hStitch : ∀ (bs s9 s10 F : BlockState),
        stepStmts (kn.body.take 9) bs = some s9 →
        evalOp (.load (storageDType gate).toTileDType (.region (Region.cast g) lastOffOp) .none) s9 = some lastV →
        s10 = s9.setReg "last_decay" (storageDType gate).toTileDType [BK] lastV →
        stepForRangeIntAux "i" 0 (BT : Int) 1 (decayPrepareLoopBody source gate BK DK scale) s10 = some F →
        exec kn bs = some F := by
      intro bs s9 s10 F hp hld hs10 hlp
      change stepStmts kn.body bs = some F
      rw [← List.take_append_drop 9 kn.body, stepStmts.append_some hp]
      dsimp only [kn]; rw [hDropEq]
      rw [stepStmts.cons_some (s' := s10) (by unfold stepStmt; rw [hld, hs10]; rfl)]
      rw [stepStmts.cons_some (by
        rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (BT : Int)) (stepV := 1)
          (by simp) (by simp [evalOp]) (by simp)]
        exact hlp), stepStmts.nil]
    refine ⟨F₁, F₂, hStitch st₁ s9₁ s10₁ F₁ hP1 hLast1 rfl hL1, hStitch st₂ s9₂ s10₂ F₂ hP2 hLast2 rfl hL2,
      hW1, hW2, agreeOn_mono hAgF fun r o ho => Or.inr ho⟩
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (decay_cumsum_prepare_foot_inBounds qg kg s_qk_h B H T BT BK DK G_k G_c G_bh hGbh hGc hTStride)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, t1, l1, ht1, hl1, hk1, ho1⟩
    rcases h₂ with ⟨_, t2, l2, ht2, hl2, hk2, ho2⟩
    obtain ⟨hik, hic, hibh⟩ := decay_addr_injective hHeadStride
      (i₁ ⟨1, by simp⟩).isLt (i₂ ⟨1, by simp⟩).isLt ht1 ht2 hl1 hl2 hk1 hk2 (ho1.symm.trans ho2)
    exact hne (grid3_ext hik hic hibh)

/-- Per-program write footprint of `decay_cumsum` `backwardKernel` (`dq_inter`, `dk_inter`, `dg`). -/
def decayBackwardOwn (dq_inter dk_inter dg : RegionName) (s_qk_h BT BK DK i_k i_c i_bh : Nat) : WriteFootprint :=
  fun (r, o) => ((r = dq_inter ∨ r = dk_inter) ∨ r = dg) ∧
    ∃ t l, t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧ o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l)

/-- Tight per-program read domain of `decay_cumsum` `backwardKernel` (balanced binary disjunction
over the 7 read regions `dq_inner, dq_inter, dk_inner, dk_inter, q, k, g`). -/
def decayBackwardRead (dq_inner dq_inter dk_inner dk_inter q k g : RegionName)
    (s_qk_h BT BK DK i_k i_c i_bh : Nat) : RegionName × Nat → Prop :=
  fun (r, o) =>
    (((r = dq_inner ∨ r = dq_inter) ∨ (r = dk_inner ∨ r = dk_inter)) ∨ ((r = q ∨ r = k) ∨ r = g)) ∧
    ∃ t l, t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧ o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l)

private def decayBackwardLoopBody (source gate : Storage) (BT BK DK : Nat) : List Stmt :=
  [ .assign .int [] "j" (.sub .int Broadcast.nil (.constInt 0) (.ref .int [] "__rev_j"))
  , .assign (storageDType gate).toTileDType [BK] "__veritile_load_0"
      (.load (storageDType gate).toTileDType (.ptr (.ref .ptr [BK] "p_g"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp gate BK)))
  , .assign .real [BK] "_g" (.castFloat (storageDType gate) .real (.ref (storageDType gate).toTileDType [BK] "__veritile_load_0"))
  , .ifThen (.eq ComparableDType.int Broadcast.nil (.ref .int [] "j")
      (.castNatToInt (.natRequire (.ge ComparableDType.nat Broadcast.nil (.constNat BT) (.constNat 1))
        (.sub .nat Broadcast.nil (.constNat BT) (.constNat 1)))))
      [ .assign .real [BK] "last_g" (.ref .real [BK] "_g") ]
  , .assign (storageDType source).toTileDType [BK] "_dq1"
      (.load (storageDType source).toTileDType (.ptr (.ref .ptr [BK] "p_dq_inner"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp source BK)))
  , .assign (storageDType source).toTileDType [BK] "_dq2"
      (.load (storageDType source).toTileDType (.ptr (.ref .ptr [BK] "p_dq_inter"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp source BK)))
  , .assign .real [BK] "_dq2"
      (.mul .real Broadcast.nil.consSame (toRealOp source BK "_dq2") (.exp2 (.ref .real [BK] "_g")))
  , .assign .real [BK] "_dq"
      (.add .real Broadcast.nil.consSame (toRealOp source BK "_dq1") (.ref .real [BK] "_dq2"))
  , .store (storageDType source).toTileDType [BK] (.ptr (.ref .ptr [BK] "p_dq_inter"))
      (implicitStoreOp source BK "_dq") (.mask (.ref .bool [BK] "mask"))
  , .assign (storageDType source).toTileDType [BK] "_dk1"
      (.load (storageDType source).toTileDType (.ptr (.ref .ptr [BK] "p_dk_inner"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp source BK)))
  , .assign (storageDType source).toTileDType [BK] "_dk2"
      (.load (storageDType source).toTileDType (.ptr (.ref .ptr [BK] "p_dk_inter"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp source BK)))
  , .assign .real [BK] "_dk2"
      (.mul .real Broadcast.nil.consSame (toRealOp source BK "_dk2")
        (.exp2 (.sub .real Broadcast.nil.consSame (.ref .real [BK] "last_g") (.ref .real [BK] "_g"))))
  , .assign .real [BK] "_dk"
      (.add .real Broadcast.nil.consSame (toRealOp source BK "_dk1") (.ref .real [BK] "_dk2"))
  , .store (storageDType source).toTileDType [BK] (.ptr (.ref .ptr [BK] "p_dk_inter"))
      (implicitStoreOp source BK "_dk") (.mask (.ref .bool [BK] "mask"))
  , .assign (storageDType source).toTileDType [BK] "_q"
      (.load (storageDType source).toTileDType (.ptr (.ref .ptr [BK] "p_q"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp source BK)))
  , .assign (storageDType source).toTileDType [BK] "_k"
      (.load (storageDType source).toTileDType (.ptr (.ref .ptr [BK] "p_k"))
        (.maskOther (.ref .bool [BK] "mask") (zeroOtherOp source BK)))
  , .assign .real [BK] "_dg"
      (.sub .real Broadcast.nil.consSame
        (.mul .real Broadcast.nil.consSame (.ref .real [BK] "_dq") (toRealOp source BK "_q"))
        (.mul .real Broadcast.nil.consSame (.ref .real [BK] "_dk") (toRealOp source BK "_k")))
  , .assign .real [BK] "cum_grad_dg"
      (.add .real Broadcast.nil.consSame (.ref .real [BK] "cum_grad_dg") (.ref .real [BK] "_dg"))
  , .store (storageDType gate).toTileDType [BK] (.ptr (.ref .ptr [BK] "p_dg"))
      (storeCastOp gate BK "cum_grad_dg") (.mask (.ref .bool [BK] "mask"))
  , .assign .ptr [BK] "p_g" (.ptrSub Broadcast.scalarR (.ref .ptr [BK] "p_g") (.constNat DK))
  , .assign .ptr [BK] "p_k" (.ptrSub Broadcast.scalarR (.ref .ptr [BK] "p_k") (.constNat DK))
  , .assign .ptr [BK] "p_q" (.ptrSub Broadcast.scalarR (.ref .ptr [BK] "p_q") (.constNat DK))
  , .assign .ptr [BK] "p_dq_inner" (.ptrSub Broadcast.scalarR (.ref .ptr [BK] "p_dq_inner") (.constNat DK))
  , .assign .ptr [BK] "p_dk_inner" (.ptrSub Broadcast.scalarR (.ref .ptr [BK] "p_dk_inner") (.constNat DK))
  , .assign .ptr [BK] "p_dq_inter" (.ptrSub Broadcast.scalarR (.ref .ptr [BK] "p_dq_inter") (.constNat DK))
  , .assign .ptr [BK] "p_dk_inter" (.ptrSub Broadcast.scalarR (.ref .ptr [BK] "p_dk_inter") (.constNat DK))
  , .assign .ptr [BK] "p_dg" (.ptrSub Broadcast.scalarR (.ref .ptr [BK] "p_dg") (.constNat DK)) ]

private theorem decay_backward_loop_lockstep (source gate : Storage)
    (dq_inner dq_inter dk_inner dk_inter q k g dg : RegionName)
    (s_qk_h BT BK DK i_k i_c i_bh : Nat) (hBT : 0 < BT) :
    ∀ (rem : Nat) (cur : Int), cur ≤ 1 → rem = (1 - cur).toNat → rem ≤ BT →
      ∀ (s₁ s₂ : BlockState) (cumV lastGV : Tile .real [BK]),
        let maskV : Tile .bool [BK] := ⟨fun j => decide (i_k * BK + j.1.val < DK)⟩
        let mkP (reg : RegionName) : Tile .ptr [BK] :=
          ⟨fun j => (reg, i_bh * s_qk_h + (i_c * BT + (rem - 1)) * DK + (i_k * BK + j.1.val))⟩
        s₁.AgreeOn (fun r o => decayBackwardRead dq_inner dq_inter dk_inner dk_inter q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
          (((r = dq_inter ∨ r = dk_inter) ∨ r = dg) ∧ ∃ t l, rem ≤ t ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
            o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) s₂ →
        s₁.regs .bool [BK] "mask" = some maskV →
        s₁.regs .real [BK] "cum_grad_dg" = some cumV →
        s₁.regs .real [BK] "last_g" = some lastGV →
        (0 < rem → s₁.regs .ptr [BK] "p_q" = some (mkP q)) →
        (0 < rem → s₁.regs .ptr [BK] "p_k" = some (mkP k)) →
        (0 < rem → s₁.regs .ptr [BK] "p_g" = some (mkP g)) →
        (0 < rem → s₁.regs .ptr [BK] "p_dg" = some (mkP dg)) →
        (0 < rem → s₁.regs .ptr [BK] "p_dq_inner" = some (mkP dq_inner)) →
        (0 < rem → s₁.regs .ptr [BK] "p_dk_inner" = some (mkP dk_inner)) →
        (0 < rem → s₁.regs .ptr [BK] "p_dq_inter" = some (mkP dq_inter)) →
        (0 < rem → s₁.regs .ptr [BK] "p_dk_inter" = some (mkP dk_inter)) →
        ∃ F₁ F₂,
          stepForRangeIntAux "__rev_j" cur 1 1 (decayBackwardLoopBody source gate BT BK DK) s₁ = some F₁ ∧
          stepForRangeIntAux "__rev_j" cur 1 1 (decayBackwardLoopBody source gate BT BK DK) s₂ = some F₂ ∧
          BlockState.WriteWithin (decayBackwardOwn dq_inter dk_inter dg s_qk_h BT BK DK i_k i_c i_bh) s₁ F₁ ∧
          BlockState.WriteWithin (decayBackwardOwn dq_inter dk_inter dg s_qk_h BT BK DK i_k i_c i_bh) s₂ F₂ ∧
          F₁.AgreeOn (fun r o => decayBackwardRead dq_inner dq_inter dk_inner dk_inter q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
            decayBackwardOwn dq_inter dk_inter dg s_qk_h BT BK DK i_k i_c i_bh (r, o)) F₂ := by
  intro rem
  induction rem with
  | zero =>
    intro cur hle hrem _ s₁ s₂ _ _ _ _ hAg _ _ _ _ _ _ _ _ _ _ _
    have hGe : 1 ≤ cur := by omega
    refine ⟨s₁, s₂, stepForRangeIntAux_ge Nat.one_ne_zero hGe, stepForRangeIntAux_ge Nat.one_ne_zero hGe,
      fun _ _ _ => rfl, fun _ _ _ => rfl, agreeOn_mono hAg fun r o ho => ?_⟩
    rcases ho with hRd | ⟨hr, t, l, ht, hl, hk, ho⟩
    · exact Or.inl hRd
    · exact Or.inr ⟨hr, t, l, Nat.zero_le t, ht, hl, hk, ho⟩
  | succ rem ih =>
    intro cur hle hrem hRemLe s₁ s₂ cumV lastGV maskV mkP hAg hMask hCum hLast
      hPq hPk hPg hPdg hPdqIn hPdkIn hPdqIt hPdkIt
    have hPos : 0 < rem + 1 := Nat.succ_pos rem
    have hLt : rem < BT := by omega
    have hCurLt : cur < 1 := by omega
    have hCurEq : 0 - cur = (rem : Int) := by omega
    let mkP_rem (reg : RegionName) : Tile .ptr [BK] :=
      ⟨fun j => (reg, i_bh * s_qk_h + (i_c * BT + rem) * DK + (i_k * BK + j.1.val))⟩
    have hMkP : ∀ reg, mkP reg = mkP_rem reg := fun _ => rfl
    have hPq' := hPq hPos; have hPk' := hPk hPos; have hPg' := hPg hPos; have hPdg' := hPdg hPos
    have hPdqIn' := hPdqIn hPos; have hPdkIn' := hPdkIn hPos; have hPdqIt' := hPdqIt hPos; have hPdkIt' := hPdkIt hPos
    rw [hMkP] at hPq' hPk' hPg' hPdg' hPdqIn' hPdkIn' hPdqIt' hPdkIt'
    let u0₁ := s₁.setReg "__rev_j" .int [] (Tile.scalar cur)
    let u0₂ := s₂.setReg "__rev_j" .int [] (Tile.scalar cur)
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg _ _ _ _
    -- 0: j = 0 - __rev_j = rem
    let u1₁ := u0₁.setReg "j" .int [] (Tile.scalar (rem : Int))
    let u1₂ := u0₂.setReg "j" .int [] (Tile.scalar (rem : Int))
    have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg _ _ _ _
    -- 1: load __veritile_load_0 from p_g
    obtain ⟨othG, hOthG1, hOthG2⟩ := evalOp_zeroOtherOp_eq gate BK u1₁ u1₂
    obtain ⟨gLdV, hG1, hG2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType gate).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_g") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp gate BK) (pad := .zero)
      (pv := mkP_rem g) (mv := maskV) (ov := othG)
      (by simp [u1₁, u0₁, BlockState.setReg, hPg']) (by rw [evalOp_ref, ← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, hPg'])
      (by simp [u1₁, u0₁, BlockState.setReg, hMask]) (by rw [evalOp_ref, ← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, hMask])
      hOthG1 hOthG2
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg1.mem (Or.inl ⟨Or.inr (Or.inr rfl), rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩))
    let u2₁ := u1₁.setReg "__veritile_load_0" (storageDType gate).toTileDType [BK] gLdV
    let u2₂ := u1₂.setReg "__veritile_load_0" (storageDType gate).toTileDType [BK] gLdV
    have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg _ _ _ gLdV
    -- 2: _g
    let gV : Tile .real [BK] := ⟨fun j => FloatDType.cast (storageDType gate) .real (gLdV.data j)⟩
    let u3₁ := u2₁.setReg "_g" .real [BK] gV
    let u3₂ := u2₂.setReg "_g" .real [BK] gV
    have hAg3 : u3₁.AgreeOn _ u3₂ := hAg2.setReg _ _ _ gV
    -- 3: if j == BT - 1: last_g = _g
    let lastGV' : Tile .real [BK] := if rem = BT - 1 then gV else lastGV
    let u4₁ := if rem = BT - 1 then u3₁.setReg "last_g" .real [BK] gV else u3₁
    let u4₂ := if rem = BT - 1 then u3₂.setReg "last_g" .real [BK] gV else u3₂
    have hIfEq : ∀ (bs : BlockState), bs.regs .int [] "j" = some (Tile.scalar (rem : Int)) →
        bs.regs .real [BK] "_g" = some gV →
        stepStmt (.ifThen (.eq ComparableDType.int Broadcast.nil (.ref .int [] "j")
          (.castNatToInt (.natRequire (.ge ComparableDType.nat Broadcast.nil (.constNat BT) (.constNat 1))
            (.sub .nat Broadcast.nil (.constNat BT) (.constNat 1)))))
          [.assign .real [BK] "last_g" (.ref .real [BK] "_g")]) bs =
          some (if rem = BT - 1 then bs.setReg "last_g" .real [BK] gV else bs) := by
      intro bs hj hg
      have hCond : evalOp (.eq ComparableDType.int Broadcast.nil (.ref .int [] "j")
          (.castNatToInt (.natRequire (.ge ComparableDType.nat Broadcast.nil (.constNat BT) (.constNat 1))
            (.sub .nat Broadcast.nil (.constNat BT) (.constNat 1))))) bs =
          some (Tile.scalar (decide (rem = BT - 1))) := by
        unfold evalOp
        simp only [evalOp, hj, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar,
          TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true,
          ComparableDType.ge, NumericDType.sub, ComparableDType.eq, decide_eq_true_eq.mpr (by omega : BT ≥ 1), ↓reduceIte,
          Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
        apply tile_ext; intro i; cases i; simp [Int.ofNat_eq_natCast]
      rw [stepStmt_ifThen_eq hCond]
      by_cases hE : rem = BT - 1
      · simp only [hE, decide_true, ↓reduceIte]
        rw [stepStmts.cons_some (s' := bs.setReg "last_g" .real [BK] gV) (by simp [stepStmt, hg]), stepStmts.nil]
      · simp only [hE, decide_false, Bool.false_eq_true, ↓reduceIte]
    have hAg4 : u4₁.AgreeOn (fun r o => decayBackwardRead dq_inner dq_inter dk_inner dk_inter q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
          (((r = dq_inter ∨ r = dk_inter) ∨ r = dg) ∧ ∃ t l, rem + 1 ≤ t ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
            o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) u4₂ := by
      by_cases hE : rem = BT - 1
      · dsimp only [u4₁, u4₂]; rw [if_pos hE, if_pos hE]; exact hAg3.setReg "last_g" .real [BK] gV
      · dsimp only [u4₁, u4₂]; rw [if_neg hE, if_neg hE]; exact hAg3
    have hU4Reg : ∀ {dt sh} (rn : RegName), rn ≠ "last_g" →
        u4₁.regs dt sh rn = u3₁.regs dt sh rn := by
      intro dt sh rn hne; by_cases hE : rem = BT - 1 <;> simp [u4₁, hE, BlockState.setReg, hne]
    have hU4Last : u4₁.regs .real [BK] "last_g" = some lastGV' := by
      by_cases hE : rem = BT - 1 <;> simp [u4₁, lastGV', hE, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hLast]
    -- 4 & 5: load _dq1, _dq2
    obtain ⟨othS1, hOS11, hOS12⟩ := evalOp_zeroOtherOp_eq source BK u4₁ u4₂
    obtain ⟨dq1V, hDq1_1, hDq1_2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_dq_inner") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp source BK) (pad := .zero)
      (pv := mkP_rem dq_inner) (mv := maskV) (ov := othS1)
      (by rw [evalOp_ref, hU4Reg "p_dq_inner" (by decide)]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPdqIn'])
      (by rw [evalOp_ref, ← hAg4.regs, hU4Reg "p_dq_inner" (by decide)]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPdqIn'])
      (by rw [evalOp_ref, hU4Reg "mask" (by decide)]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hMask])
      (by rw [evalOp_ref, ← hAg4.regs, hU4Reg "mask" (by decide)]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hMask])
      hOS11 hOS12
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg4.mem (Or.inl ⟨Or.inl (Or.inl (Or.inl rfl)), rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩))
    let u5₁ := u4₁.setReg "_dq1" (storageDType source).toTileDType [BK] dq1V
    let u5₂ := u4₂.setReg "_dq1" (storageDType source).toTileDType [BK] dq1V
    have hAg5 : u5₁.AgreeOn _ u5₂ := hAg4.setReg _ _ _ dq1V
    obtain ⟨othS2, hOS21, hOS22⟩ := evalOp_zeroOtherOp_eq source BK u5₁ u5₂
    obtain ⟨dq2V, hDq2_1, hDq2_2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_dq_inter") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp source BK) (pad := .zero)
      (pv := mkP_rem dq_inter) (mv := maskV) (ov := othS2)
      (by simp [u5₁, BlockState.setReg, hU4Reg "p_dq_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdqIt'])
      (by rw [evalOp_ref, ← hAg5.regs]; simp [u5₁, BlockState.setReg, hU4Reg "p_dq_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdqIt'])
      (by simp [u5₁, BlockState.setReg, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by rw [evalOp_ref, ← hAg5.regs]; simp [u5₁, BlockState.setReg, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      hOS21 hOS22
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg5.mem (Or.inl ⟨Or.inl (Or.inl (Or.inr rfl)), rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩))
    let u6₁ := u5₁.setReg "_dq2" (storageDType source).toTileDType [BK] dq2V
    let u6₂ := u5₂.setReg "_dq2" (storageDType source).toTileDType [BK] dq2V
    have hAg6 : u6₁.AgreeOn _ u6₂ := hAg5.setReg _ _ _ dq2V
    -- 6 & 7: _dq2, _dq
    obtain ⟨dq2rV, hDq2r1, hDq2r2, hAg7⟩ := stepStmt_assign_opaque_agree (d := .real) "_dq2"
      (.mul .real Broadcast.nil.consSame (toRealOp source BK "_dq2") (.exp2 (.ref .real [BK] "_g")))
      hAg6
      (evalOp_ex_mul
        (evalOp_toRealOp_ex source BK "_dq2" dq2V (by simp [u6₁, BlockState.setReg]))
        (evalOp_ex_exp2 ⟨gV, by simp [u6₁, u5₁, BlockState.setReg, hU4Reg "_g" (by decide), u3₁]⟩))
      (safeAt_mul_intro (safeAt_toRealOp source BK "_dq2" u6₁) (by solve_safeAt))
    let u7₁ := u6₁.setReg "_dq2" .real [BK] dq2rV
    let u7₂ := u6₂.setReg "_dq2" .real [BK] dq2rV
    have hAg7' : u7₁.AgreeOn _ u7₂ := hAg7
    obtain ⟨dqV, hDq1, hDq2, hAg8⟩ := stepStmt_assign_opaque_agree (d := .real) "_dq"
      (.add .real Broadcast.nil.consSame (toRealOp source BK "_dq1") (.ref .real [BK] "_dq2"))
      hAg7'
      (evalOp_ex_add
        (evalOp_toRealOp_ex source BK "_dq1" dq1V (by simp [u7₁, u6₁, u5₁, BlockState.setReg]))
        ⟨dq2rV, by simp [u7₁, BlockState.setReg]⟩)
      (safeAt_add_intro (safeAt_toRealOp source BK "_dq1" u7₁) (by solve_safeAt))
    let u8₁ := u7₁.setReg "_dq" .real [BK] dqV
    let u8₂ := u7₂.setReg "_dq" .real [BK] dqV
    have hAg8' : u8₁.AgreeOn _ u8₂ := hAg8
    -- 8: store p_dq_inter
    obtain ⟨dqSv, hDqSv1, hDqSv2⟩ := evalOp_implicitStoreOp_agree source BK "_dq"
      (u₁ := u8₁) (u₂ := u8₂) (v := dqV)
      (by simp [u8₁, BlockState.setReg]) (by rw [← hAg8'.regs]; simp [u8₁, BlockState.setReg])
    obtain ⟨u9₁, u9₂, hStDq1, hStDq2, hWDq1, hWDq2, hR9, hAg9⟩ := stepStmt_store_ptr_mask_agree
      (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_dq_inter") (val := implicitStoreOp source BK "_dq") (m := .ref .bool [BK] "mask")
      (pv := mkP_rem dq_inter) (vv := dqSv) (mv := maskV)
      (own := decayBackwardOwn dq_inter dk_inter dg s_qk_h BT BK DK i_k i_c i_bh) hAg8' hDqSv1 hDqSv2
      (by simp [u8₁, u7₁, u6₁, u5₁, BlockState.setReg, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by rw [evalOp_ref, ← hAg8'.regs]; simp [u8₁, u7₁, u6₁, u5₁, BlockState.setReg, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by simp [u8₁, u7₁, u6₁, u5₁, BlockState.setReg, hU4Reg "p_dq_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdqIt'])
      (by rw [evalOp_ref, ← hAg8'.regs]; simp [u8₁, u7₁, u6₁, u5₁, BlockState.setReg, hU4Reg "p_dq_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdqIt'])
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact ⟨Or.inl (Or.inl rfl), rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩)
    -- 9 & 10: load _dk1, _dk2
    obtain ⟨othS3, hOS31, hOS32⟩ := evalOp_zeroOtherOp_eq source BK u9₁ u9₂
    obtain ⟨dk1V, hDk1_1, hDk1_2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_dk_inner") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp source BK) (pad := .zero)
      (pv := mkP_rem dk_inner) (mv := maskV) (ov := othS3)
      (by rw [evalOp_ref, hR9]; simp [u8₁, u7₁, u6₁, u5₁, BlockState.setReg, hU4Reg "p_dk_inner" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIn'])
      (by rw [evalOp_ref, ← hAg9.regs, hR9]; simp [u8₁, u7₁, u6₁, u5₁, BlockState.setReg, hU4Reg "p_dk_inner" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIn'])
      (by rw [evalOp_ref, hR9]; simp [u8₁, u7₁, u6₁, u5₁, BlockState.setReg, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by rw [evalOp_ref, ← hAg9.regs, hR9]; simp [u8₁, u7₁, u6₁, u5₁, BlockState.setReg, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      hOS31 hOS32
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg9.mem (Or.inl (Or.inl ⟨Or.inl (Or.inr (Or.inl rfl)), rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩)))
    let u10₁ := u9₁.setReg "_dk1" (storageDType source).toTileDType [BK] dk1V
    let u10₂ := u9₂.setReg "_dk1" (storageDType source).toTileDType [BK] dk1V
    have hAg10 : u10₁.AgreeOn _ u10₂ := hAg9.setReg _ _ _ dk1V
    obtain ⟨othS4, hOS41, hOS42⟩ := evalOp_zeroOtherOp_eq source BK u10₁ u10₂
    obtain ⟨dk2V, hDk2_1, hDk2_2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_dk_inter") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp source BK) (pad := .zero)
      (pv := mkP_rem dk_inter) (mv := maskV) (ov := othS4)
      (by simp [u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dk_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIt'])
      (by rw [evalOp_ref, ← hAg10.regs]; simp [u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dk_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIt'])
      (by simp [u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by rw [evalOp_ref, ← hAg10.regs]; simp [u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      hOS41 hOS42
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg10.mem (Or.inl (Or.inl ⟨Or.inl (Or.inr (Or.inr rfl)), rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩)))
    let u11₁ := u10₁.setReg "_dk2" (storageDType source).toTileDType [BK] dk2V
    let u11₂ := u10₂.setReg "_dk2" (storageDType source).toTileDType [BK] dk2V
    have hAg11 : u11₁.AgreeOn _ u11₂ := hAg10.setReg _ _ _ dk2V
    -- 11 & 12: _dk2, _dk
    obtain ⟨dk2rV, hDk2r1, hDk2r2, hAg12⟩ := stepStmt_assign_opaque_agree (d := .real) "_dk2"
      (.mul .real Broadcast.nil.consSame (toRealOp source BK "_dk2")
        (.exp2 (.sub .real Broadcast.nil.consSame (.ref .real [BK] "last_g") (.ref .real [BK] "_g"))))
      hAg11
      (evalOp_ex_mul
        (evalOp_toRealOp_ex source BK "_dk2" dk2V (by simp [u11₁, BlockState.setReg]))
        (evalOp_ex_exp2 (evalOp_ex_sub
          ⟨lastGV', by simp [u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Last]⟩
          ⟨gV, by simp [u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "_g" (by decide), u3₁]⟩)))
      (safeAt_mul_intro (safeAt_toRealOp source BK "_dk2" u11₁) (by solve_safeAt))
    let u12₁ := u11₁.setReg "_dk2" .real [BK] dk2rV
    let u12₂ := u11₂.setReg "_dk2" .real [BK] dk2rV
    have hAg12' : u12₁.AgreeOn _ u12₂ := hAg12
    obtain ⟨dkV, hDk1, hDk2, hAg13⟩ := stepStmt_assign_opaque_agree (d := .real) "_dk"
      (.add .real Broadcast.nil.consSame (toRealOp source BK "_dk1") (.ref .real [BK] "_dk2"))
      hAg12'
      (evalOp_ex_add
        (evalOp_toRealOp_ex source BK "_dk1" dk1V (by simp [u12₁, u11₁, u10₁, BlockState.setReg]))
        ⟨dk2rV, by simp [u12₁, BlockState.setReg]⟩)
      (safeAt_add_intro (safeAt_toRealOp source BK "_dk1" u12₁) (by solve_safeAt))
    let u13₁ := u12₁.setReg "_dk" .real [BK] dkV
    let u13₂ := u12₂.setReg "_dk" .real [BK] dkV
    have hAg13' : u13₁.AgreeOn _ u13₂ := hAg13
    -- 13: store p_dk_inter
    obtain ⟨dkSv, hDkSv1, hDkSv2⟩ := evalOp_implicitStoreOp_agree source BK "_dk"
      (u₁ := u13₁) (u₂ := u13₂) (v := dkV)
      (by simp [u13₁, BlockState.setReg]) (by rw [← hAg13'.regs]; simp [u13₁, BlockState.setReg])
    obtain ⟨u14₁, u14₂, hStDk1, hStDk2, hWDk1, hWDk2, hR14, hAg14⟩ := stepStmt_store_ptr_mask_agree
      (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_dk_inter") (val := implicitStoreOp source BK "_dk") (m := .ref .bool [BK] "mask")
      (pv := mkP_rem dk_inter) (vv := dkSv) (mv := maskV)
      (own := decayBackwardOwn dq_inter dk_inter dg s_qk_h BT BK DK i_k i_c i_bh) hAg13' hDkSv1 hDkSv2
      (by simp [u13₁, u12₁, u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by rw [evalOp_ref, ← hAg13'.regs]; simp [u13₁, u12₁, u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by simp [u13₁, u12₁, u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dk_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIt'])
      (by rw [evalOp_ref, ← hAg13'.regs]; simp [u13₁, u12₁, u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dk_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIt'])
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact ⟨Or.inl (Or.inr rfl), rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩)
    -- 14 & 15: load _q, _k
    obtain ⟨othS5, hOS51, hOS52⟩ := evalOp_zeroOtherOp_eq source BK u14₁ u14₂
    obtain ⟨qV, hQ1, hQ2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_q") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp source BK) (pad := .zero)
      (pv := mkP_rem q) (mv := maskV) (ov := othS5)
      (by rw [evalOp_ref, hR14]; simp [u13₁, u12₁, u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_q" (by decide), u3₁, u2₁, u1₁, u0₁, hPq'])
      (by rw [evalOp_ref, ← hAg14.regs, hR14]; simp [u13₁, u12₁, u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_q" (by decide), u3₁, u2₁, u1₁, u0₁, hPq'])
      (by rw [evalOp_ref, hR14]; simp [u13₁, u12₁, u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by rw [evalOp_ref, ← hAg14.regs, hR14]; simp [u13₁, u12₁, u11₁, u10₁, BlockState.setReg, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      hOS51 hOS52
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg14.mem (Or.inl (Or.inl (Or.inl ⟨Or.inr (Or.inl (Or.inl rfl)), rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩))))
    let u15₁ := u14₁.setReg "_q" (storageDType source).toTileDType [BK] qV
    let u15₂ := u14₂.setReg "_q" (storageDType source).toTileDType [BK] qV
    have hAg15 : u15₁.AgreeOn _ u15₂ := hAg14.setReg _ _ _ qV
    obtain ⟨othS6, hOS61, hOS62⟩ := evalOp_zeroOtherOp_eq source BK u15₁ u15₂
    obtain ⟨kV, hK1, hK2⟩ := evalOp_load_ptr_maskOther_agree (dt := (storageDType source).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_k") (m := .ref .bool [BK] "mask") (oth := zeroOtherOp source BK) (pad := .zero)
      (pv := mkP_rem k) (mv := maskV) (ov := othS6)
      (by simp [u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_k" (by decide), u3₁, u2₁, u1₁, u0₁, hPk'])
      (by rw [evalOp_ref, ← hAg15.regs]; simp [u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_k" (by decide), u3₁, u2₁, u1₁, u0₁, hPk'])
      (by simp [u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by rw [evalOp_ref, ← hAg15.regs]; simp [u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      hOS61 hOS62
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact hAg15.mem (Or.inl (Or.inl (Or.inl ⟨Or.inr (Or.inl (Or.inr rfl)), rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩))))
    let u16₁ := u15₁.setReg "_k" (storageDType source).toTileDType [BK] kV
    let u16₂ := u15₂.setReg "_k" (storageDType source).toTileDType [BK] kV
    have hAg16 : u16₁.AgreeOn _ u16₂ := hAg15.setReg _ _ _ kV
    -- 16 & 17: _dg, cum_grad_dg
    obtain ⟨dgV, hDg1, hDg2, hAg17⟩ := stepStmt_assign_opaque_agree (d := .real) "_dg"
      (.sub .real Broadcast.nil.consSame
        (.mul .real Broadcast.nil.consSame (.ref .real [BK] "_dq") (toRealOp source BK "_q"))
        (.mul .real Broadcast.nil.consSame (.ref .real [BK] "_dk") (toRealOp source BK "_k")))
      hAg16
      (evalOp_ex_sub
        (evalOp_ex_mul
          ⟨dqV, by simp [u16₁, u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁]⟩
          (evalOp_toRealOp_ex source BK "_q" qV (by simp [u16₁, u15₁, BlockState.setReg])))
        (evalOp_ex_mul
          ⟨dkV, by simp [u16₁, u15₁, BlockState.setReg, hR14, u13₁]⟩
          (evalOp_toRealOp_ex source BK "_k" kV (by simp [u16₁, BlockState.setReg]))))
      (safeAt_sub_intro
        (safeAt_mul_intro (by solve_safeAt) (safeAt_toRealOp source BK "_q" u16₁))
        (safeAt_mul_intro (by solve_safeAt) (safeAt_toRealOp source BK "_k" u16₁)))
    let u17₁ := u16₁.setReg "_dg" .real [BK] dgV
    let u17₂ := u16₂.setReg "_dg" .real [BK] dgV
    have hAg17' : u17₁.AgreeOn _ u17₂ := hAg17
    obtain ⟨cumV', hCum1, hCum2, hAg18⟩ := stepStmt_assign_opaque_agree (d := .real) "cum_grad_dg"
      (.add .real Broadcast.nil.consSame (.ref .real [BK] "cum_grad_dg") (.ref .real [BK] "_dg"))
      hAg17'
      (evalOp_ex_add
        ⟨cumV, by simp [u17₁, u16₁, u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "cum_grad_dg" (by decide), u3₁, u2₁, u1₁, u0₁, hCum]⟩
        ⟨dgV, by simp [u17₁, BlockState.setReg]⟩)
    let u18₁ := u17₁.setReg "cum_grad_dg" .real [BK] cumV'
    let u18₂ := u17₂.setReg "cum_grad_dg" .real [BK] cumV'
    have hAg18' : u18₁.AgreeOn _ u18₂ := hAg18
    -- 18: store p_dg
    obtain ⟨dgSv, hDgSv1, hDgSv2⟩ := evalOp_storeCastOp_agree gate BK "cum_grad_dg"
      (u₁ := u18₁) (u₂ := u18₂) (v := cumV')
      (by simp [u18₁, BlockState.setReg]) (by rw [← hAg18'.regs]; simp [u18₁, BlockState.setReg])
    obtain ⟨u19₁, u19₂, hStDg1, hStDg2, hWDg1, hWDg2, hR19, hAg19⟩ := stepStmt_store_ptr_mask_agree
      (dt := (storageDType gate).toTileDType) (sh := [BK])
      (ptr := .ref .ptr [BK] "p_dg") (val := storeCastOp gate BK "cum_grad_dg") (m := .ref .bool [BK] "mask")
      (pv := mkP_rem dg) (vv := dgSv) (mv := maskV)
      (own := decayBackwardOwn dq_inter dk_inter dg s_qk_h BT BK DK i_k i_c i_bh) hAg18' hDgSv1 hDgSv2
      (by simp [u18₁, u17₁, u16₁, u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by rw [evalOp_ref, ← hAg18'.regs]; simp [u18₁, u17₁, u16₁, u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "mask" (by decide), u3₁, u2₁, u1₁, u0₁, hMask])
      (by simp [u18₁, u17₁, u16₁, u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dg" (by decide), u3₁, u2₁, u1₁, u0₁, hPdg'])
      (by rw [evalOp_ref, ← hAg18'.regs]; simp [u18₁, u17₁, u16₁, u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dg" (by decide), u3₁, u2₁, u1₁, u0₁, hPdg'])
      (fun j ha => by
        have hk : i_k * BK + j.1.val < DK := by simpa [maskV, decide_eq_true_eq] using ha
        exact ⟨Or.inr rfl, rem, j.1.val, hLt, j.1.isLt, hk, rfl⟩)
    -- 19..26: 8 ptr -= DK
    let mkP_sub (reg : RegionName) : Tile .ptr [BK] :=
      ⟨fun j => (reg, (i_bh * s_qk_h + (i_c * BT + rem) * DK + (i_k * BK + j.1.val)) - DK)⟩
    have hSubEq : 0 < rem → ∀ reg, mkP_sub reg = ⟨fun j => (reg, i_bh * s_qk_h + (i_c * BT + (rem - 1)) * DK + (i_k * BK + j.1.val))⟩ := by
      intro hRPos reg; apply tile_ext; intro j; simp only [mkP_sub]; congr 1
      have h1 : i_c * BT + rem = (i_c * BT + (rem - 1)) + 1 := by omega
      rw [h1, Nat.add_mul, Nat.one_mul]; omega
    have hPtrSub : ∀ (bs : BlockState) (rn : RegName) (reg : RegionName),
        bs.regs .ptr [BK] rn = some (mkP_rem reg) →
        stepStmt (.assign .ptr [BK] rn (.ptrSub Broadcast.scalarR (.ref .ptr [BK] rn) (.constNat DK))) bs =
          some (bs.setReg rn .ptr [BK] (mkP_sub reg)) := by
      intro bs rn reg hr
      unfold stepStmt; simp only [evalOp, hr, Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg rn .ptr [BK]); apply tile_ext; intro j
      simp [mkP_rem, mkP_sub, Tile.ptrSub, Broadcast.leftIndex, Broadcast.rightIndex]
    let decAll (bs : BlockState) : BlockState :=
      (((((((bs.setReg "p_g" .ptr [BK] (mkP_sub g)).setReg "p_k" .ptr [BK] (mkP_sub k)).setReg
        "p_q" .ptr [BK] (mkP_sub q)).setReg "p_dq_inner" .ptr [BK] (mkP_sub dq_inner)).setReg
        "p_dk_inner" .ptr [BK] (mkP_sub dk_inner)).setReg "p_dq_inter" .ptr [BK] (mkP_sub dq_inter)).setReg
        "p_dk_inter" .ptr [BK] (mkP_sub dk_inter)).setReg "p_dg" .ptr [BK] (mkP_sub dg)
    let u20₁ := decAll u19₁; let u20₂ := decAll u19₂
    have hBody1 : stepStmts (decayBackwardLoopBody source gate BT BK DK) u0₁ = some u20₁ := by
      dsimp only [decayBackwardLoopBody]
      rw [stepStmts.cons_some (s' := u1₁) (by
        have hrv : u0₁.regs .int [] "__rev_j" = some (Tile.scalar cur) := by simp [u0₁, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hrv, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (u0₁.setReg "j" .int []); apply tile_ext; intro i; cases i
        simp [Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.sub, hCurEq])]
      rw [stepStmts.cons_some (s' := u2₁) (by unfold stepStmt; rw [hG1]; rfl)]
      rw [stepStmts.cons_some (s' := u3₁) (by unfold stepStmt; unfold evalOp; simp [u2₁, u3₁, gV, BlockState.setReg])]
      rw [stepStmts.cons_some (s' := u4₁) (hIfEq u3₁ (by simp [u3₁, u2₁, u1₁, BlockState.setReg]) (by simp [u3₁, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := u5₁) (by unfold stepStmt; rw [hDq1_1]; rfl)]
      rw [stepStmts.cons_some (s' := u6₁) (by unfold stepStmt; rw [hDq2_1]; rfl)]
      rw [stepStmts.cons_some (s' := u7₁) hDq2r1]
      rw [stepStmts.cons_some (s' := u8₁) hDq1]
      rw [stepStmts.cons_some (s' := u9₁) hStDq1]
      rw [stepStmts.cons_some (s' := u10₁) (by unfold stepStmt; rw [hDk1_1]; rfl)]
      rw [stepStmts.cons_some (s' := u11₁) (by unfold stepStmt; rw [hDk2_1]; rfl)]
      rw [stepStmts.cons_some (s' := u12₁) hDk2r1]
      rw [stepStmts.cons_some (s' := u13₁) hDk1]
      rw [stepStmts.cons_some (s' := u14₁) hStDk1]
      rw [stepStmts.cons_some (s' := u15₁) (by unfold stepStmt; rw [hQ1]; rfl)]
      rw [stepStmts.cons_some (s' := u16₁) (by unfold stepStmt; rw [hK1]; rfl)]
      rw [stepStmts.cons_some (s' := u17₁) hDg1]
      rw [stepStmts.cons_some (s' := u18₁) hCum1]
      rw [stepStmts.cons_some (s' := u19₁) hStDg1]
      rw [stepStmts.cons_some (hPtrSub u19₁ "p_g" g (by rw [hR19]; simp [u18₁, u17₁, u16₁, u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_g" (by decide), u3₁, u2₁, u1₁, u0₁, hPg']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_k" k (by simp [BlockState.setReg, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_k" (by decide), u3₁, u2₁, u1₁, u0₁, hPk']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_q" q (by simp [BlockState.setReg, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_q" (by decide), u3₁, u2₁, u1₁, u0₁, hPq']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dq_inner" dq_inner (by simp [BlockState.setReg, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dq_inner" (by decide), u3₁, u2₁, u1₁, u0₁, hPdqIn']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dk_inner" dk_inner (by simp [BlockState.setReg, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dk_inner" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIn']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dq_inter" dq_inter (by simp [BlockState.setReg, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dq_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdqIt']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dk_inter" dk_inter (by simp [BlockState.setReg, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dk_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIt']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dg" dg (by simp [BlockState.setReg, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dg" (by decide), u3₁, u2₁, u1₁, u0₁, hPdg']))]
      exact stepStmts.nil
    have hBody2 : stepStmts (decayBackwardLoopBody source gate BT BK DK) u0₂ = some u20₂ := by
      dsimp only [decayBackwardLoopBody]
      rw [stepStmts.cons_some (s' := u1₂) (by
        have hrv : u0₂.regs .int [] "__rev_j" = some (Tile.scalar cur) := by simp [u0₂, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hrv, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (u0₂.setReg "j" .int []); apply tile_ext; intro i; cases i
        simp [Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.sub, hCurEq])]
      rw [stepStmts.cons_some (s' := u2₂) (by unfold stepStmt; rw [hG2]; rfl)]
      rw [stepStmts.cons_some (s' := u3₂) (by unfold stepStmt; unfold evalOp; simp [u2₂, u3₂, gV, BlockState.setReg])]
      rw [stepStmts.cons_some (s' := u4₂) (hIfEq u3₂ (by simp [u3₂, u2₂, u1₂, BlockState.setReg]) (by simp [u3₂, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := u5₂) (by unfold stepStmt; rw [hDq1_2]; rfl)]
      rw [stepStmts.cons_some (s' := u6₂) (by unfold stepStmt; rw [hDq2_2]; rfl)]
      rw [stepStmts.cons_some (s' := u7₂) hDq2r2]
      rw [stepStmts.cons_some (s' := u8₂) hDq2]
      rw [stepStmts.cons_some (s' := u9₂) hStDq2]
      rw [stepStmts.cons_some (s' := u10₂) (by unfold stepStmt; rw [hDk1_2]; rfl)]
      rw [stepStmts.cons_some (s' := u11₂) (by unfold stepStmt; rw [hDk2_2]; rfl)]
      rw [stepStmts.cons_some (s' := u12₂) hDk2r2]
      rw [stepStmts.cons_some (s' := u13₂) hDk2]
      rw [stepStmts.cons_some (s' := u14₂) hStDk2]
      rw [stepStmts.cons_some (s' := u15₂) (by unfold stepStmt; rw [hQ2]; rfl)]
      rw [stepStmts.cons_some (s' := u16₂) (by unfold stepStmt; rw [hK2]; rfl)]
      rw [stepStmts.cons_some (s' := u17₂) hDg2]
      rw [stepStmts.cons_some (s' := u18₂) hCum2]
      rw [stepStmts.cons_some (s' := u19₂) hStDg2]
      rw [stepStmts.cons_some (hPtrSub u19₂ "p_g" g (by rw [← hAg19.regs, hR19]; simp [u18₁, u17₁, u16₁, u15₁, BlockState.setReg, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_g" (by decide), u3₁, u2₁, u1₁, u0₁, hPg']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_k" k (by simp [BlockState.setReg, ← hAg19.regs, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_k" (by decide), u3₁, u2₁, u1₁, u0₁, hPk']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_q" q (by simp [BlockState.setReg, ← hAg19.regs, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_q" (by decide), u3₁, u2₁, u1₁, u0₁, hPq']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dq_inner" dq_inner (by simp [BlockState.setReg, ← hAg19.regs, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dq_inner" (by decide), u3₁, u2₁, u1₁, u0₁, hPdqIn']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dk_inner" dk_inner (by simp [BlockState.setReg, ← hAg19.regs, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dk_inner" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIn']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dq_inter" dq_inter (by simp [BlockState.setReg, ← hAg19.regs, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dq_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdqIt']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dk_inter" dk_inter (by simp [BlockState.setReg, ← hAg19.regs, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dk_inter" (by decide), u3₁, u2₁, u1₁, u0₁, hPdkIt']))]
      rw [stepStmts.cons_some (hPtrSub _ "p_dg" dg (by simp [BlockState.setReg, ← hAg19.regs, hR19, u18₁, u17₁, u16₁, u15₁, hR14, u13₁, u12₁, u11₁, u10₁, hR9, u8₁, u7₁, u6₁, u5₁, hU4Reg "p_dg" (by decide), u3₁, u2₁, u1₁, u0₁, hPdg']))]
      exact stepStmts.nil
    have hAg20 : u20₁.AgreeOn (fun r o => decayBackwardRead dq_inner dq_inter dk_inner dk_inter q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
        (((r = dq_inter ∨ r = dk_inter) ∨ r = dg) ∧ ∃ t l, rem ≤ t ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
          o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) u20₂ :=
      ((((((((agreeOn_mono hAg19 fun r o ho => by
        rcases ho with hRd | ⟨hr, t, l, htr, htB, hl, hk, ho⟩
        · exact Or.inl (Or.inl (Or.inl (Or.inl hRd)))
        · by_cases hEq : t = rem
          · subst hEq
            rcases hr with (rfl | rfl) | rfl
            · exact Or.inl (Or.inl (Or.inr ⟨⟨⟨l, hl⟩, PUnit.unit⟩, by simp [maskV, hk], Prod.ext rfl ho.symm⟩))
            · exact Or.inl (Or.inr ⟨⟨⟨l, hl⟩, PUnit.unit⟩, by simp [maskV, hk], Prod.ext rfl ho.symm⟩)
            · exact Or.inr ⟨⟨⟨l, hl⟩, PUnit.unit⟩, by simp [maskV, hk], Prod.ext rfl ho.symm⟩
          · exact Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, t, l, by omega, htB, hl, hk, ho⟩)))).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    obtain ⟨F₁, F₂, hRec1, hRec2, hRW1, hRW2, hAgF⟩ :=
      ih (cur + 1) (by omega) (by omega) (by omega) u20₁ u20₂ cumV' lastGV' hAg20
        (by
          have h1 : u20₁.regs .bool [BK] "mask" = u19₁.regs .bool [BK] "mask" := by simp [u20₁, decAll]
          have h2 : u18₁.regs .bool [BK] "mask" = u14₁.regs .bool [BK] "mask" := by simp [u18₁, u17₁, u16₁, u15₁]
          have h3 : u13₁.regs .bool [BK] "mask" = u9₁.regs .bool [BK] "mask" := by simp [u13₁, u12₁, u11₁, u10₁]
          have h4 : u8₁.regs .bool [BK] "mask" = u4₁.regs .bool [BK] "mask" := by simp [u8₁, u7₁, u6₁, u5₁]
          rw [h1, hR19, h2, hR14, h3, hR9, h4, hU4Reg "mask" (by decide)]
          simp [u3₁, u2₁, u1₁, u0₁, hMask, maskV])
        (by simp [u20₁, decAll, hR19, u18₁])
        (by
          have h1 : u20₁.regs .real [BK] "last_g" = u19₁.regs .real [BK] "last_g" := by simp [u20₁, decAll]
          have h2 : u18₁.regs .real [BK] "last_g" = u14₁.regs .real [BK] "last_g" := by simp [u18₁, u17₁, u16₁, u15₁]
          have h3 : u13₁.regs .real [BK] "last_g" = u9₁.regs .real [BK] "last_g" := by simp [u13₁, u12₁, u11₁, u10₁]
          have h4 : u8₁.regs .real [BK] "last_g" = u4₁.regs .real [BK] "last_g" := by simp [u8₁, u7₁, u6₁, u5₁]
          rw [h1, hR19, h2, hR14, h3, hR9, h4]; exact hU4Last)
        (fun hP => by dsimp only; rw [← hSubEq hP]; simp [u20₁, decAll])
        (fun hP => by dsimp only; rw [← hSubEq hP]; simp [u20₁, decAll])
        (fun hP => by dsimp only; rw [← hSubEq hP]; simp [u20₁, decAll])
        (fun hP => by dsimp only; rw [← hSubEq hP]; simp [u20₁, decAll])
        (fun hP => by dsimp only; rw [← hSubEq hP]; simp [u20₁, decAll])
        (fun hP => by dsimp only; rw [← hSubEq hP]; simp [u20₁, decAll])
        (fun hP => by dsimp only; rw [← hSubEq hP]; simp [u20₁, decAll])
        (fun hP => by dsimp only; rw [← hSubEq hP]; simp [u20₁, decAll])
    have hStep1 : stepForRangeIntAux "__rev_j" cur 1 1 (decayBackwardLoopBody source gate BT BK DK) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt Nat.one_ne_zero hCurLt]
      simp only [u0₁] at hBody1; rw [hBody1]; exact hRec1
    have hStep2 : stepForRangeIntAux "__rev_j" cur 1 1 (decayBackwardLoopBody source gate BT BK DK) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt Nat.one_ne_zero hCurLt]
      simp only [u0₂] at hBody2; rw [hBody2]; exact hRec2
    have hMem8_1 : u8₁.mem = s₁.mem := by
      by_cases hE : rem = BT - 1
      · dsimp only [u8₁, u7₁, u6₁, u5₁, u4₁]; rw [if_pos hE]; rfl
      · dsimp only [u8₁, u7₁, u6₁, u5₁, u4₁]; rw [if_neg hE]; rfl
    have hMem8_2 : u8₂.mem = s₂.mem := by
      by_cases hE : rem = BT - 1
      · dsimp only [u8₂, u7₂, u6₂, u5₂, u4₂]; rw [if_pos hE]; rfl
      · dsimp only [u8₂, u7₂, u6₂, u5₂, u4₂]; rw [if_neg hE]; rfl
    refine ⟨F₁, F₂, hStep1, hStep2,
      fun r o hnot => (congrFun (congrFun hMem8_1.symm r) o).trans
        ((hWDq1 r o hnot).trans ((hWDk1 r o hnot).trans ((hWDg1 r o hnot).trans (hRW1 r o hnot)))),
      fun r o hnot => (congrFun (congrFun hMem8_2.symm r) o).trans
        ((hWDq2 r o hnot).trans ((hWDk2 r o hnot).trans ((hWDg2 r o hnot).trans (hRW2 r o hnot)))), hAgF⟩

/-- Row 5 (`decay_cumsum` backward): every written cell lies in `dq_inter`, `dk_inter`, or `dg`
within `[0, B * H * s_qk_h)`. -/
theorem decay_cumsum_backward_foot_inBounds (dq_inter dk_inter dg : RegionName)
    (s_qk_h B H T BT BK DK G_k G_c G_bh : Nat)
    (hGbh : G_bh ≤ B * H) (hGc : G_c * BT ≤ T) (hTStride : T * DK ≤ s_qk_h)
    (idx : GridIndex ⟨[G_k, G_c, G_bh]⟩) (r : RegionName) (o : Nat)
    (ha : decayBackwardOwn dq_inter dk_inter dg s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) (r, o)) :
    o < regionAlloc3 dq_inter dk_inter dg (B * H * s_qk_h) r := by
  rcases ha with ⟨hr, t, l, ht, _, hk, rfl⟩
  simp only [regionAlloc3, hr, ↓reduceIte]
  exact decay_offset_inBounds hGbh hGc hTStride idx ht hk

/-- Full structural `GridStructural` theorem for `decay_cumsum` `backwardKernel` (all `(source, gate)` profiles). -/
theorem decay_cumsum_backward_structural (source gate : Storage)
    (dq_inner dq_inter dk_inner dk_inter q k g dg : RegionName)
    (s_qk_h s_qk_t s_qk_d B H T BT BK DK : Nat) (scale : ℝ) (G_k G_c G_bh : Nat)
    (hBT : 0 < BT) (hGbh : G_bh ≤ B * H) (hGc : G_c * BT ≤ T) (hTStride : T * DK ≤ s_qk_h) (s : BlockState) :
    GridStructural (backwardKernel source gate dq_inner dq_inter dk_inner dk_inter q k g dg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel
      ⟨[G_k, G_c, G_bh]⟩
      (fun idx => decayBackwardOwn dq_inter dk_inter dg s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => decayBackwardRead dq_inner dq_inter dk_inner dk_inter q k g s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (regionAlloc3 dq_inter dk_inter dg (B * H * s_qk_h)) s := by
  have hHeadStride : G_c * BT * DK ≤ s_qk_h := le_trans (Nat.mul_le_mul_right DK hGc) hTStride
  let ptrInit (reg : RegionName) : Op .ptr [BK] :=
    .ptrAdd Broadcast.scalarL (.ptrBase reg)
      (.castIntToNat (.add .int Broadcast.scalarR
        (.add .int Broadcast.scalarL
          (.add .int Broadcast.nil
            (.mul .int Broadcast.nil (.ref .int [] "i_bh") (.castNatToInt (.constNat s_qk_h)))
            (.mul .int Broadcast.nil (.ref .int [] "i_k") (.castNatToInt (.constNat BK))))
          (.castNatToInt (.arange BK)))
        (.mul .int Broadcast.nil
          (.sub .int Broadcast.nil
            (.add .int Broadcast.nil
              (.mul .int Broadcast.nil (.ref .int [] "i_c") (.castNatToInt (.constNat BT)))
              (.castNatToInt (.constNat BT)))
            (.constInt 1))
          (.castNatToInt (.constNat DK)))))
  have hPreEq : (backwardKernel source gate dq_inner dq_inter dk_inner dk_inter q k g dg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel.body.take 14 =
      [ .assign .int [] "i_k" (.castNatToInt (.programId 0))
      , .assign .int [] "i_c" (.castNatToInt (.programId 1))
      , .assign .int [] "i_bh" (.castNatToInt (.programId 2))
      , .assign .ptr [BK] "p_q" (ptrInit q)
      , .assign .ptr [BK] "p_k" (ptrInit k)
      , .assign .ptr [BK] "p_g" (ptrInit g)
      , .assign .ptr [BK] "p_dg" (ptrInit dg)
      , .assign .ptr [BK] "p_dq_inner" (ptrInit dq_inner)
      , .assign .ptr [BK] "p_dk_inner" (ptrInit dk_inner)
      , .assign .ptr [BK] "p_dq_inter" (ptrInit dq_inter)
      , .assign .ptr [BK] "p_dk_inter" (ptrInit dk_inter)
      , .assign .real [BK] "cum_grad_dg" (.full [BK] (.const 0))
      , .assign .bool [BK] "mask"
          (.lt ComparableDType.int Broadcast.scalarR
            (.add .int Broadcast.scalarL (.mul .int Broadcast.nil (.ref .int [] "i_k") (.castNatToInt (.constNat BK)))
              (.castNatToInt (.arange BK)))
            (.castNatToInt (.constNat DK)))
      , .assign .real [BK] "last_g" (.full [BK] (.const 0)) ] := by cases source <;> cases gate <;> rfl
  have hDropEq : (backwardKernel source gate dq_inner dq_inter dk_inner dk_inter q k g dg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel.body.drop 14 =
      [ .forRangeInt "__rev_j"
          (.sub .int Broadcast.nil (.constInt 0)
            (.castNatToInt (.natRequire (.ge ComparableDType.nat Broadcast.nil (.constNat BT) (.constNat 1))
              (.sub .nat Broadcast.nil (.constNat BT) (.constNat 1)))))
          (.castNatToInt (.constNat 1)) (.constNat 1)
          (decayBackwardLoopBody source gate BT BK DK) ] := by cases source <;> cases gate <;> rfl
  let kn := (backwardKernel source gate dq_inner dq_inter dk_inner dk_inter q k g dg s_qk_h s_qk_t s_qk_d B H T BT BK DK scale).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G_k, G_c, G_bh]⟩),
      ProgramStructural kn
        (decayBackwardOwn dq_inter dk_inter dg s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
        (decayBackwardRead dq_inner dq_inter dk_inner dk_inter q k g s_qk_h BT BK DK (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
        (st.withGridIndex idx) := by
    intro st idx
    apply ProgramStructural.ofLockstep
    intro st₁ st₂ hAg hpids _ _ _
    let i_k := idx.toPids 0; let i_c := idx.toPids 1; let i_bh := idx.toPids 2
    have hp0 : st₁.pids 0 = i_k := by rw [hpids]; rfl
    have hp1 : st₁.pids 1 = i_c := by rw [hpids]; rfl
    have hp2 : st₁.pids 2 = i_bh := by rw [hpids]; rfl
    let mkP0 (reg : RegionName) : Tile .ptr [BK] :=
      ⟨fun j => (reg, i_bh * s_qk_h + (i_c * BT + (BT - 1)) * DK + (i_k * BK + j.1.val))⟩
    let zeroV : Tile .real [BK] := ⟨fun _ => some 0⟩
    let maskV : Tile .bool [BK] := ⟨fun j => decide (i_k * BK + j.1.val < DK)⟩
    let mkInit14 (bs : BlockState) : BlockState :=
      (((((((((((((bs.setReg "i_k" .int [] (Tile.scalar (i_k : Int))).setReg
        "i_c" .int [] (Tile.scalar (i_c : Int))).setReg
        "i_bh" .int [] (Tile.scalar (i_bh : Int))).setReg
        "p_q" .ptr [BK] (mkP0 q)).setReg
        "p_k" .ptr [BK] (mkP0 k)).setReg
        "p_g" .ptr [BK] (mkP0 g)).setReg
        "p_dg" .ptr [BK] (mkP0 dg)).setReg
        "p_dq_inner" .ptr [BK] (mkP0 dq_inner)).setReg
        "p_dk_inner" .ptr [BK] (mkP0 dk_inner)).setReg
        "p_dq_inter" .ptr [BK] (mkP0 dq_inter)).setReg
        "p_dk_inter" .ptr [BK] (mkP0 dk_inter)).setReg
        "cum_grad_dg" .real [BK] zeroV).setReg
        "mask" .bool [BK] maskV).setReg
        "last_g" .real [BK] zeroV
    have hPtrStep : ∀ (bs : BlockState) (rn : RegName) (reg : RegionName),
        bs.regs .int [] "i_bh" = some (Tile.scalar (i_bh : Int)) →
        bs.regs .int [] "i_c" = some (Tile.scalar (i_c : Int)) →
        bs.regs .int [] "i_k" = some (Tile.scalar (i_k : Int)) →
        stepStmt (.assign .ptr [BK] rn (ptrInit reg)) bs = some (bs.setReg rn .ptr [BK] (mkP0 reg)) := by
      intro bs rn reg hbh hc hk
      unfold stepStmt; dsimp only [ptrInit]
      simp only [evalOp, hbh, hc, hk, Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg rn .ptr [BK]); apply tile_ext; intro j
      simp only [mkP0, Tile.ptrAdd, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
        NumericDType.add, NumericDType.sub, NumericDType.mul, Int.ofNat_eq_natCast, Nat.zero_add]
      congr 1
      have hSub : ((i_c : Int) * (BT : Int) + (BT : Int) - 1) = (((i_c * BT + (BT - 1) : Nat) : Int)) := by
        rw [← Int.natCast_mul]; omega
      rw [hSub, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul,
        ← Int.natCast_add, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]; ring
    have hPre14 : ∀ (bs : BlockState), bs.pids 0 = i_k → bs.pids 1 = i_c → bs.pids 2 = i_bh →
        stepStmts (kn.body.take 14) bs = some (mkInit14 bs) := by
      intro bs h0 h1 h2
      dsimp only [kn]; rw [hPreEq]
      let p1 := bs.setReg "i_k" .int [] (Tile.scalar (i_k : Int))
      let p2 := p1.setReg "i_c" .int [] (Tile.scalar (i_c : Int))
      let p3 := p2.setReg "i_bh" .int [] (Tile.scalar (i_bh : Int))
      let p4 := p3.setReg "p_q" .ptr [BK] (mkP0 q)
      let p5 := p4.setReg "p_k" .ptr [BK] (mkP0 k)
      let p6 := p5.setReg "p_g" .ptr [BK] (mkP0 g)
      let p7 := p6.setReg "p_dg" .ptr [BK] (mkP0 dg)
      let p8 := p7.setReg "p_dq_inner" .ptr [BK] (mkP0 dq_inner)
      let p9 := p8.setReg "p_dk_inner" .ptr [BK] (mkP0 dk_inner)
      let p10 := p9.setReg "p_dq_inter" .ptr [BK] (mkP0 dq_inter)
      let p11 := p10.setReg "p_dk_inter" .ptr [BK] (mkP0 dk_inter)
      let p12 := p11.setReg "cum_grad_dg" .real [BK] zeroV
      let p13 := p12.setReg "mask" .bool [BK] maskV
      let p14 := p13.setReg "last_g" .real [BK] zeroV
      rw [stepStmts.cons_some (s' := p1) (by simp [stepStmt, evalOp, h0, p1])]
      rw [stepStmts.cons_some (s' := p2) (by simp [stepStmt, evalOp, h1, p2, p1])]
      rw [stepStmts.cons_some (s' := p3) (by simp [stepStmt, evalOp, h2, p3, p2, p1])]
      rw [stepStmts.cons_some (s' := p4) (hPtrStep p3 "p_q" q (by simp [p3, BlockState.setReg]) (by simp [p3, p2, BlockState.setReg]) (by simp [p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p5) (hPtrStep p4 "p_k" k (by simp [p4, p3, BlockState.setReg]) (by simp [p4, p3, p2, BlockState.setReg]) (by simp [p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p6) (hPtrStep p5 "p_g" g (by simp [p5, p4, p3, BlockState.setReg]) (by simp [p5, p4, p3, p2, BlockState.setReg]) (by simp [p5, p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p7) (hPtrStep p6 "p_dg" dg (by simp [p6, p5, p4, p3, BlockState.setReg]) (by simp [p6, p5, p4, p3, p2, BlockState.setReg]) (by simp [p6, p5, p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p8) (hPtrStep p7 "p_dq_inner" dq_inner (by simp [p7, p6, p5, p4, p3, BlockState.setReg]) (by simp [p7, p6, p5, p4, p3, p2, BlockState.setReg]) (by simp [p7, p6, p5, p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p9) (hPtrStep p8 "p_dk_inner" dk_inner (by simp [p8, p7, p6, p5, p4, p3, BlockState.setReg]) (by simp [p8, p7, p6, p5, p4, p3, p2, BlockState.setReg]) (by simp [p8, p7, p6, p5, p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p10) (hPtrStep p9 "p_dq_inter" dq_inter (by simp [p9, p8, p7, p6, p5, p4, p3, BlockState.setReg]) (by simp [p9, p8, p7, p6, p5, p4, p3, p2, BlockState.setReg]) (by simp [p9, p8, p7, p6, p5, p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p11) (hPtrStep p10 "p_dk_inter" dk_inter (by simp [p10, p9, p8, p7, p6, p5, p4, p3, BlockState.setReg]) (by simp [p10, p9, p8, p7, p6, p5, p4, p3, p2, BlockState.setReg]) (by simp [p10, p9, p8, p7, p6, p5, p4, p3, p2, p1, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := p12) (by unfold stepStmt; unfold evalOp; simp [p12, zeroV])]
      rw [stepStmts.cons_some (s' := p13) (by
        have hik12 : p12.regs .int [] "i_k" = some (Tile.scalar (i_k : Int)) := by
          simp [p12, p11, p10, p9, p8, p7, p6, p5, p4, p3, p2, p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hik12, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p12.setReg "mask" .bool [BK]); apply tile_ext; intro j
        simp only [maskV, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, NumericDType.mul, ComparableDType.lt, Int.ofNat_eq_natCast, decide_eq_decide]
        change ((i_k : Int) * (BK : Int) + (j.1.val : Int) < (DK : Int)) ↔ (i_k * BK + j.1.val < DK)
        rw [← Int.natCast_mul]; omega)]
      rw [stepStmts.cons_some (s' := p14) (by unfold stepStmt; unfold evalOp; simp [p14, zeroV])]
      exact stepStmts.nil
    let s14₁ := mkInit14 st₁; let s14₂ := mkInit14 st₂
    have hP1 := hPre14 st₁ hp0 hp1 hp2
    have hP2 := hPre14 st₂ (by rw [← hAg.pids]; exact hp0) (by rw [← hAg.pids]; exact hp1) (by rw [← hAg.pids]; exact hp2)
    let lo : Int := 0 - ((BT - 1 : Nat) : Int)
    have hLoLe : lo ≤ 1 := by dsimp only [lo]; omega
    have hLoToNat : BT = (1 - lo).toNat := by dsimp only [lo]; omega
    have hAg14 : s14₁.AgreeOn (fun r o => decayBackwardRead dq_inner dq_inter dk_inner dk_inter q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
        (((r = dq_inter ∨ r = dk_inter) ∨ r = dg) ∧ ∃ t l, BT ≤ t ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
          o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) s14₂ := by
      have hB : st₁.AgreeOn (fun r o => decayBackwardRead dq_inner dq_inter dk_inner dk_inter q k g s_qk_h BT BK DK i_k i_c i_bh (r, o) ∨
          (((r = dq_inter ∨ r = dk_inter) ∨ r = dg) ∧ ∃ t l, BT ≤ t ∧ t < BT ∧ l < BK ∧ i_k * BK + l < DK ∧
            o = i_bh * s_qk_h + (i_c * BT + t) * DK + (i_k * BK + l))) st₂ :=
        agreeOn_mono hAg fun r o ho => by
          rcases ho with h | ⟨_, t, _, ht1, ht2, _⟩
          · exact h
          · omega
      exact (((((((((((((hB.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    obtain ⟨F₁, F₂, hL1, hL2, hW1, hW2, hAgF⟩ :=
      decay_backward_loop_lockstep source gate dq_inner dq_inter dk_inner dk_inter q k g dg
        s_qk_h BT BK DK i_k i_c i_bh hBT BT lo hLoLe hLoToNat (Nat.le_refl BT)
        s14₁ s14₂ zeroV zeroV hAg14
        (by simp [s14₁, mkInit14, BlockState.setReg, maskV]) (by simp [s14₁, mkInit14, BlockState.setReg, zeroV])
        (by simp [s14₁, mkInit14, BlockState.setReg, zeroV])
        (fun _ => by simp [s14₁, mkInit14, BlockState.setReg, mkP0]) (fun _ => by simp [s14₁, mkInit14, BlockState.setReg, mkP0])
        (fun _ => by simp [s14₁, mkInit14, BlockState.setReg, mkP0]) (fun _ => by simp [s14₁, mkInit14, BlockState.setReg, mkP0])
        (fun _ => by simp [s14₁, mkInit14, BlockState.setReg, mkP0]) (fun _ => by simp [s14₁, mkInit14, BlockState.setReg, mkP0])
        (fun _ => by simp [s14₁, mkInit14, BlockState.setReg, mkP0]) (fun _ => by simp [s14₁, mkInit14, BlockState.setReg, mkP0])
    have hStitch : ∀ (bs s14 F : BlockState),
        stepStmts (kn.body.take 14) bs = some s14 →
        stepForRangeIntAux "__rev_j" lo 1 1 (decayBackwardLoopBody source gate BT BK DK) s14 = some F →
        exec kn bs = some F := by
      intro bs s14 F hp hlp
      change stepStmts kn.body bs = some F
      rw [← List.take_append_drop 14 kn.body, stepStmts.append_some hp]
      dsimp only [kn]; rw [hDropEq]
      rw [stepStmts.cons_some (by
        rw [stepStmt_forRangeInt_eq (loV := lo) (hiV := 1) (stepV := 1)
          (by unfold evalOp
              simp only [evalOp, lo, Tile.cop, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar,
                TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true,
                ComparableDType.ge, NumericDType.sub, decide_eq_true_eq.mpr (by omega : BT ≥ 1), ↓reduceIte,
                Bind.bind, Option.bind, Option.some.injEq]
              apply tile_ext; intro i; cases i; simp [Int.ofNat_eq_natCast])
          (by simp [evalOp]) (by simp)]
        exact hlp), stepStmts.nil]
    refine ⟨F₁, F₂, hStitch st₁ s14₁ F₁ hP1 hL1, hStitch st₂ s14₂ F₂ hP2 hL2,
      hW1, hW2, agreeOn_mono hAgF fun r o ho => Or.inr ho⟩
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (decay_cumsum_backward_foot_inBounds dq_inter dk_inter dg s_qk_h B H T BT BK DK G_k G_c G_bh hGbh hGc hTStride)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, t1, l1, ht1, hl1, hk1, ho1⟩
    rcases h₂ with ⟨_, t2, l2, ht2, hl2, hk2, ho2⟩
    obtain ⟨hik, hic, hibh⟩ := decay_addr_injective hHeadStride
      (i₁ ⟨1, by simp⟩).isLt (i₂ ⟨1, by simp⟩).isLt ht1 ht2 hl1 hl2 hk1 hk2 (ho1.symm.trans ho2)
    exact hne (grid3_ext hik hic hibh)

end DecayCumsumRow

/-! ### Row 7: `softmax_flaggems` (`forward_noninner`, `forward_inner`, `backward_noninner`, `backward_inner`)

`VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2` provides all four FP32 FlagGems softmax kernels,
each supporting both `ONE_TILE_PER_CTA = true` (single tile per CTA, `n < min TILE_N N`) and
`ONE_TILE_PER_CTA = false` (multi-tile streaming with `prev_multiple_of(N, TILE_N)`):
- `forward_noninner`: 2D grid `(G_m, G_k)`, requires `0 < TILE_N`.
- `forward_inner`: 1D grid `(G_m)`, requires `0 < TILE_N` and (when `ONE_TILE_PER_CTA = false`) `0 < N`
  so `prev_multiple_of(N, TILE_N) = ((N + TILE_N - 1) / TILE_N - 1) * TILE_N ≥ 0`.
- `backward_noninner`: 2D grid `(G_m, G_k)`, requires `0 < TILE_N` when `ONE_TILE_PER_CTA = false`.
- `backward_inner`: 1D grid `(G_m)`, requires `0 < TILE_N` when `ONE_TILE_PER_CTA = false`.

All four kernels project cleanly via `ComputeKernel.toAlgorithm?` (`rfl`), and all proofs are purely
structural (`GridStructural`, opaque FP payload; zero FP value, rounding, NaN, or tie claims). -/
section SoftmaxFlaggemsRow

open VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2

private theorem stepStmt_store_region_mask_agree_regs {dt : TileDType} {sh : TileShape}
    {reg : Region dt} {off : Op .nat sh} {val : Op dt sh} {m : Op .bool sh}
    {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : BlockState} {ov : Tile .nat sh} {vv : Tile dt sh} {mv : Tile .bool sh}
    (hAg : s₁.AgreeOn P s₂)
    (hv1 : evalOp val s₁ = some vv) (hv2 : evalOp val s₂ = some vv)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (ho1 : evalOp off s₁ = some ov) (ho2 : evalOp off s₂ = some ov)
    (hOwn : ∀ i, mv.data i = true → own (Region.cast reg, ov.data i)) :
    ∃ s₁' s₂',
      stepStmt (.store dt sh (.region reg off) val (.mask m)) s₁ = some s₁' ∧
      stepStmt (.store dt sh (.region reg off) val (.mask m)) s₂ = some s₂' ∧
      BlockState.WriteWithin own s₁ s₁' ∧
      BlockState.WriteWithin own s₂ s₂' ∧
      s₁'.regs = s₁.regs ∧
      s₁'.AgreeOn (fun r o => P r o ∨ ∃ i : TileIndex sh, mv.data i = true ∧ r = Region.cast reg ∧ o = ov.data i) s₂' := by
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
    rcases h with hP | ⟨i, ha, hr, ho⟩
    · exact Or.inl hP
    · exact Or.inr ⟨i, TileShape.mem_allIndices sh i, ha, hr.symm, ho.symm⟩

private theorem fg_noninner_addr_injective {N K TILE_K : Nat}
    {pm1 pk1 n1 l1 pm2 pk2 n2 l2 : Nat}
    (hn1 : n1 < N) (hn2 : n2 < N)
    (hl1 : l1 < TILE_K) (hl2 : l2 < TILE_K)
    (hk1 : pk1 * TILE_K + l1 < K) (hk2 : pk2 * TILE_K + l2 < K)
    (hEq : pm1 * N * K + n1 * K + (pk1 * TILE_K + l1) =
           pm2 * N * K + n2 * K + (pk2 * TILE_K + l2)) :
    pm1 = pm2 ∧ pk1 = pk2 := by
  have hNK1 : n1 * K + (pk1 * TILE_K + l1) < N * K := by
    have h1 : n1 * K + (pk1 * TILE_K + l1) < (n1 + 1) * K := by simp only [Nat.add_mul, Nat.one_mul]; omega
    have h2 : (n1 + 1) * K ≤ N * K := Nat.mul_le_mul_right K hn1
    omega
  have hNK2 : n2 * K + (pk2 * TILE_K + l2) < N * K := by
    have h1 : n2 * K + (pk2 * TILE_K + l2) < (n2 + 1) * K := by simp only [Nat.add_mul, Nat.one_mul]; omega
    have h2 : (n2 + 1) * K ≤ N * K := Nat.mul_le_mul_right K hn2
    omega
  have hEq' : pm1 * (N * K) + (n1 * K + (pk1 * TILE_K + l1)) =
              pm2 * (N * K) + (n2 * K + (pk2 * TILE_K + l2)) := by
    simp only [Nat.mul_assoc] at hEq ⊢; omega
  have hpm : pm1 = pm2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (pm1 + 1) * (N * K) ≤ pm2 * (N * K) := Nat.mul_le_mul_right (N * K) hlt
      simp only [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (pm2 + 1) * (N * K) ≤ pm1 * (N * K) := Nat.mul_le_mul_right (N * K) hgt
      simp only [Nat.add_mul, Nat.one_mul] at this; omega
  have hRem : n1 * K + (pk1 * TILE_K + l1) = n2 * K + (pk2 * TILE_K + l2) := by
    rw [hpm] at hEq'; omega
  have hn : n1 = n2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (n1 + 1) * K ≤ n2 * K := Nat.mul_le_mul_right K hlt
      simp only [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (n2 + 1) * K ≤ n1 * K := Nat.mul_le_mul_right K hgt
      simp only [Nat.add_mul, Nat.one_mul] at this; omega
  have hCol : pk1 * TILE_K + l1 = pk2 * TILE_K + l2 := by rw [hn] at hRem; omega
  have hpk : pk1 = pk2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (pk1 + 1) * TILE_K ≤ pk2 * TILE_K := Nat.mul_le_mul_right TILE_K hlt
      simp only [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (pk2 + 1) * TILE_K ≤ pk1 * TILE_K := Nat.mul_le_mul_right TILE_K hgt
      simp only [Nat.add_mul, Nat.one_mul] at this; omega
  exact ⟨hpm, hpk⟩

private theorem fg_bwd_inner_addr_injective {N TILE_M : Nat}
    {pm1 i1 n1 pm2 i2 n2 : Nat}
    (hi1 : i1 < TILE_M) (hi2 : i2 < TILE_M)
    (hn1 : n1 < N) (hn2 : n2 < N)
    (hEq : (pm1 * TILE_M + i1) * N + n1 = (pm2 * TILE_M + i2) * N + n2) :
    pm1 = pm2 := by
  have hRow : pm1 * TILE_M + i1 = pm2 * TILE_M + i2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (pm1 * TILE_M + i1) * N + N ≤ (pm2 * TILE_M + i2) * N := by
        simpa [Nat.add_mul, Nat.one_mul] using Nat.mul_le_mul_right N hlt
      omega
    · have : (pm2 * TILE_M + i2) * N + N ≤ (pm1 * TILE_M + i1) * N := by
        simpa [Nat.add_mul, Nat.one_mul] using Nat.mul_le_mul_right N hgt
      omega
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have : (pm1 + 1) * TILE_M ≤ pm2 * TILE_M := Nat.mul_le_mul_right TILE_M hlt
    simp only [Nat.add_mul, Nat.one_mul] at this; omega
  · have : (pm2 + 1) * TILE_M ≤ pm1 * TILE_M := Nat.mul_le_mul_right TILE_M hgt
    simp only [Nat.add_mul, Nat.one_mul] at this; omega

private def fgPrevMultipleStmts (r0 r1 r2 : RegName) (N TILE_N : Nat) : List Stmt :=
  [ .assign .int [] r0 (.constInt (N : Int))
  , .assign .nat [] r1 (.constNat TILE_N)
  , .assign .int [] r2
      (.sub .int Broadcast.nil
        (.mul .int Broadcast.nil
          (.tritonDiv IntegralDType.int Broadcast.nil
            (.add .int Broadcast.nil (.ref .int [] r0)
              (.sub .int Broadcast.nil (.castNatToInt (.ref .nat [] r1)) (.constInt 1)))
            (.intRequire (.ne ComparableDType.int Broadcast.nil (.castNatToInt (.ref .nat [] r1)) (.constInt 0))
              (.castNatToInt (.ref .nat [] r1))))
          (.castNatToInt (.ref .nat [] r1)))
        (.castNatToInt (.ref .nat [] r1)))
  , .assign .int [] "previous_multiple" (.ref .int [] r2) ]

private theorem fg_prev_multiple_of_eval (r0 r1 r2 : RegName) (h01 : r0 ≠ r1)
    (N TILE_N : Nat) (hTN : 0 < TILE_N) (bs : BlockState) :
    let q : Nat := (N + TILE_N - 1) / TILE_N
    let pm : Int := (q : Int) * (TILE_N : Int) - (TILE_N : Int)
    stepStmts (fgPrevMultipleStmts r0 r1 r2 N TILE_N) bs =
      some ((((bs.setReg r0 .int [] (Tile.scalar (N : Int))).setReg
        r1 .nat [] (Tile.scalar TILE_N)).setReg
        r2 .int [] (Tile.scalar pm)).setReg
        "previous_multiple" .int [] (Tile.scalar pm)) := by
  intro q pm
  dsimp only [fgPrevMultipleStmts]
  let p1 := bs.setReg r0 .int [] (Tile.scalar (N : Int))
  let p2 := p1.setReg r1 .nat [] (Tile.scalar TILE_N)
  let p3 := p2.setReg r2 .int [] (Tile.scalar pm)
  let p4 := p3.setReg "previous_multiple" .int [] (Tile.scalar pm)
  rw [stepStmts.cons_some (s' := p1) (by simp [stepStmt, p1])]
  rw [stepStmts.cons_some (s' := p2) (by simp [stepStmt, p2])]
  rw [stepStmts.cons_some (s' := p3) (by
    have hr0 : p2.regs .int [] r0 = some (Tile.scalar (N : Int)) := by simp [p2, p1, BlockState.setReg, h01]
    have hr1 : p2.regs .nat [] r1 = some (Tile.scalar TILE_N) := by simp [p2, BlockState.setReg]
    have hReq : evalOp (.intRequire (.ne ComparableDType.int Broadcast.nil (.castNatToInt (.ref .nat [] r1)) (.constInt 0))
        (.castNatToInt (.ref .nat [] r1))) p2 = some (Tile.scalar (TILE_N : Int)) := by
      unfold evalOp
      simp only [evalOp, hr1, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar,
        TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true,
        ComparableDType.ne, Int.ofNat_eq_natCast, decide_eq_true_eq.mpr (Int.ofNat_ne_zero.mpr (Nat.ne_of_gt hTN)),
        ↓reduceIte, Bind.bind, Option.bind]
    unfold stepStmt
    simp only [Op.tritonDiv, Op.truncDiv, IntegerExpr.sameShape, evalOp, hr0, hr1, hReq,
      Bind.bind, Option.bind, Option.some.injEq]
    apply congrArg (p2.setReg r2 .int []); apply tile_ext; intro i; cases i
    simp only [Tile.select, Tile.cop, Tile.bop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.sub, NumericDType.mul, IntegralDType.floorDiv, ComparableDType.lt,
      Int.add_zero, Int.zero_add, Int.ofNat_eq_natCast, pm, q]
    have hSum : (N : Int) + ((TILE_N : Int) - 1) = ((N + TILE_N - 1 : Nat) : Int) := by omega
    have hNonNeg : ¬((N + TILE_N - 1 : Nat) : Int) < 0 := not_lt.mpr (Int.natCast_nonneg _)
    rw [hSum]
    simp only [hNonNeg, decide_false, Bool.false_eq_true, ↓reduceIte, Int.natCast_ediv])]
  rw [stepStmts.cons_some (s' := p4) (by simp [stepStmt, p4, p3, BlockState.setReg])]
  exact stepStmts.nil

/-- `softmax_flaggems` `forward_noninner` projects cleanly to `AlgKernel`. -/
theorem softmax_flaggems_forward_noninner_toAlgorithm_ok
    (output_ptr input_ptr : RegionName) (M N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool) :
    (forward_noninner output_ptr input_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA).toAlgorithm? =
      Except.ok (forward_noninner output_ptr input_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA).toAlgKernel := rfl

/-- `softmax_flaggems` `forward_inner` projects cleanly to `AlgKernel`. -/
theorem softmax_flaggems_forward_inner_toAlgorithm_ok
    (output_ptr input_ptr : RegionName) (M N TILE_N : Nat) (ONE_TILE_PER_CTA : Bool) :
    (forward_inner output_ptr input_ptr M N TILE_N ONE_TILE_PER_CTA).toAlgorithm? =
      Except.ok (forward_inner output_ptr input_ptr M N TILE_N ONE_TILE_PER_CTA).toAlgKernel := rfl

/-- `softmax_flaggems` `backward_noninner` projects cleanly to `AlgKernel`. -/
theorem softmax_flaggems_backward_noninner_toAlgorithm_ok
    (out_ptr out_grad_ptr in_grad_ptr : RegionName) (M N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool) :
    (backward_noninner out_ptr out_grad_ptr in_grad_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA).toAlgorithm? =
      Except.ok (backward_noninner out_ptr out_grad_ptr in_grad_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA).toAlgKernel := rfl

/-- `softmax_flaggems` `backward_inner` projects cleanly to `AlgKernel`. -/
theorem softmax_flaggems_backward_inner_toAlgorithm_ok
    (out_ptr out_grad_ptr in_grad_ptr : RegionName) (M N TILE_M TILE_N : Nat) (ONE_TILE_PER_CTA : Bool) :
    (backward_inner out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA).toAlgorithm? =
      Except.ok (backward_inner out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA).toAlgKernel := rfl

/-- Per-program write footprint of `softmax_flaggems` `forward_noninner`. -/
def fgFwdNoninnerOwn (output_ptr : RegionName) (N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool)
    (pid_m pid_k : Nat) : WriteFootprint :=
  fun (r, o) => r = output_ptr ∧ ∃ n l,
    (if ONE_TILE_PER_CTA then n < min TILE_N N else n < N) ∧
    l < TILE_K ∧ pid_k * TILE_K + l < K ∧ o = pid_m * N * K + n * K + (pid_k * TILE_K + l)

/-- Tight per-program read domain of `softmax_flaggems` `forward_noninner`. -/
def fgFwdNoninnerRead (input_ptr : RegionName) (N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool)
    (pid_m pid_k : Nat) : RegionName × Nat → Prop :=
  fun (r, o) => r = input_ptr ∧ ∃ n l,
    (if ONE_TILE_PER_CTA then n < min TILE_N N else n < N) ∧
    l < TILE_K ∧ pid_k * TILE_K + l < K ∧ o = pid_m * N * K + n * K + (pid_k * TILE_K + l)

private def fgFwdNoninnerLoop1Body (input_ptr : RegionName) (N K TILE_N TILE_K : Nat) : List Stmt :=
  [ .assign .int [TILE_N] "n_offsets"
      (.add .int Broadcast.scalarL (.ref .int [] "start_n") (.castNatToInt (.arange TILE_N)))
  , .assign .int [TILE_N, TILE_K] "offsets"
      (.add .int Broadcast.nil.consL.leadR
        (.add .int Broadcast.scalarL
          (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
          (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) (.constInt (K : Int))))
        (.ref .int [TILE_K] "k_offsets"))
  , .assign .bool [TILE_N, TILE_K] "mask"
      (.boolAnd Broadcast.nil.consL.leadR
        (.lt ComparableDType.int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) (.constInt (N : Int)))
        (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_K] "k_offsets") (.constInt (K : Int))))
  , .assign .real [TILE_N, TILE_K] "inp"
      (.load .real (.region input_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
        (.maskOther (.ref .bool [TILE_N, TILE_K] "mask") (.broadcast .negInf [TILE_N, TILE_K])))
  , .assign .real [TILE_N, TILE_K] "m_new"
      (.maximumFloat .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "m") (.ref .real [TILE_N, TILE_K] "inp"))
  , .assign .real [TILE_N, TILE_K] "alpha"
      (.exp (.sub .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "m") (.ref .real [TILE_N, TILE_K] "m_new")))
  , .assign .real [TILE_N, TILE_K] "z"
      (.add .real Broadcast.nil.consSame.consSame
        (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "z") (.ref .real [TILE_N, TILE_K] "alpha"))
        (.exp (.sub .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "inp") (.ref .real [TILE_N, TILE_K] "m_new"))))
  , .assign .real [TILE_N, TILE_K] "m" (.ref .real [TILE_N, TILE_K] "m_new") ]

private def fgFwdNoninnerLoop2Body (output_ptr input_ptr : RegionName) (N K TILE_N TILE_K : Nat) : List Stmt :=
  [ .assign .int [TILE_N] "n_offsets"
      (.add .int Broadcast.scalarL
        (.sub .int Broadcast.nil (.ref .int [] "previous_multiple") (.ref .int [] "start_n"))
        (.castNatToInt (.arange TILE_N)))
  , .assign .int [TILE_N, TILE_K] "offsets"
      (.add .int Broadcast.nil.consL.leadR
        (.add .int Broadcast.scalarL
          (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
          (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) (.constInt (K : Int))))
        (.ref .int [TILE_K] "k_offsets"))
  , .assign .bool [TILE_N, TILE_K] "mask"
      (.boolAnd Broadcast.nil.consL.consR
        (.lt ComparableDType.int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) (.constInt (N : Int)))
        (.lt ComparableDType.int Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .int [TILE_K] "k_offsets")) (.constInt (K : Int))))
  , .assign .real [TILE_N, TILE_K] "inp"
      (.load .real (.region input_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
        (.maskOther (.ref .bool [TILE_N, TILE_K] "mask") (.broadcast .negInf [TILE_N, TILE_K])))
  , .assign .real [TILE_N, TILE_K] "o"
      (.div .real Broadcast.nil.consSame.consR
        (.exp (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "inp")
          (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "m"))))
        (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "z")))
  , .store .real [TILE_N, TILE_K]
      (.region output_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
      (.ref .real [TILE_N, TILE_K] "o") (.mask (.ref .bool [TILE_N, TILE_K] "mask")) ]

private theorem fg_fwd_noninner_loop1_lockstep (input_ptr : RegionName)
    (N K TILE_N TILE_K pid_m pid_k : Nat) (hTN : 0 < TILE_N) :
    ∀ (rem step : Nat), rem = (N + TILE_N - 1) / TILE_N - step →
      ∀ (s₁ s₂ : BlockState) (mV zV : Tile .real [TILE_N, TILE_K]),
        let kOffV : Tile .int [TILE_K] := ⟨fun j => ((pid_k * TILE_K + j.1.val : Nat) : Int)⟩
        s₁.AgreeOn (fun r o => fgFwdNoninnerRead input_ptr N K TILE_N TILE_K false pid_m pid_k (r, o)) s₂ →
        s₁.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
        s₁.regs .int [TILE_K] "k_offsets" = some kOffV →
        s₁.regs .real [TILE_N, TILE_K] "m" = some mV →
        s₁.regs .real [TILE_N, TILE_K] "z" = some zV →
        ∃ F₁ F₂ mV' zV',
          stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K) s₁ = some F₁ ∧
          stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K) s₂ = some F₂ ∧
          F₁.mem = s₁.mem ∧ F₂.mem = s₂.mem ∧
          F₁.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
          F₁.regs .int [TILE_K] "k_offsets" = some kOffV ∧
          F₁.regs .real [TILE_N, TILE_K] "m" = some mV' ∧
          F₁.regs .real [TILE_N, TILE_K] "z" = some zV' ∧
          F₁.AgreeOn (fun r o => fgFwdNoninnerRead input_ptr N K TILE_N TILE_K false pid_m pid_k (r, o)) F₂ := by
  intro rem
  induction rem with
  | zero =>
    intro step hrem s₁ s₂ mV zV kOffV hAg hPm hKo hM hZ
    have hGe : (N : Int) ≤ ((step * TILE_N : Nat) : Int) := by
      have hq : (N + TILE_N - 1) / TILE_N ≤ step := by omega
      have h1 : N ≤ ((N + TILE_N - 1) / TILE_N) * TILE_N := nat_le_cdiv_mul' N TILE_N hTN
      have h2 : ((N + TILE_N - 1) / TILE_N) * TILE_N ≤ step * TILE_N := Nat.mul_le_mul_right TILE_N hq
      omega
    exact ⟨s₁, s₂, mV, zV, stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe,
      stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe, rfl, rfl, hPm, hKo, hM, hZ, hAg⟩
  | succ rem ih =>
    intro step hrem s₁ s₂ mV zV kOffV hAg hPm hKo hM hZ
    have hStepLt : step * TILE_N < N := by
      have hlt : step < (N + TILE_N - 1) / TILE_N := by omega
      have hle : step + 1 ≤ (N + TILE_N - 1) / TILE_N := hlt
      have hmul : (step + 1) * TILE_N ≤ ((N + TILE_N - 1) / TILE_N) * TILE_N := Nat.mul_le_mul_right TILE_N hle
      have hdm : ((N + TILE_N - 1) / TILE_N) * TILE_N ≤ N + TILE_N - 1 := by
        rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
      simp only [Nat.add_mul, Nat.one_mul] at hmul; omega
    let u0₁ := s₁.setReg "start_n" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    let u0₂ := s₂.setReg "start_n" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg _ _ _ _
    let nOffV : Tile .int [TILE_N] := ⟨fun j => ((step * TILE_N + j.1.val : Nat) : Int)⟩
    let offV : Tile .int [TILE_N, TILE_K] :=
      ⟨fun j => ((pid_m * N * K + (step * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val) : Nat) : Int)⟩
    let maskV : Tile .bool [TILE_N, TILE_K] :=
      ⟨fun j => decide (step * TILE_N + j.1.val < N) && decide (pid_k * TILE_K + j.2.1.val < K)⟩
    let mkPre3 (bs : BlockState) : BlockState :=
      ((bs.setReg "n_offsets" .int [TILE_N] nOffV).setReg "offsets" .int [TILE_N, TILE_K] offV).setReg
        "mask" .bool [TILE_N, TILE_K] maskV
    have hPre3 : ∀ bs : BlockState,
        bs.regs .int [] "start_n" = some (Tile.scalar ((step * TILE_N : Nat) : Int)) →
        bs.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
        bs.regs .int [TILE_K] "k_offsets" = some kOffV →
        stepStmts ((fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K).take 3) bs = some (mkPre3 bs) := by
      intro bs hst hpm hko
      dsimp only [fgFwdNoninnerLoop1Body, List.take, mkPre3]
      let p1 := bs.setReg "n_offsets" .int [TILE_N] nOffV
      let p2 := p1.setReg "offsets" .int [TILE_N, TILE_K] offV
      let p3 := p2.setReg "mask" .bool [TILE_N, TILE_K] maskV
      rw [stepStmts.cons_some (s' := p1) (by
        unfold stepStmt; simp only [evalOp, hst, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (bs.setReg "n_offsets" .int [TILE_N]); apply tile_ext; intro j
        simp only [nOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, Int.ofNat_eq_natCast]; exact (Int.natCast_add _ _).symm)]
      rw [stepStmts.cons_some (s' := p2) (by
        have hE : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) p1 =
            some (Tile.expandDim ⟨1, by simp⟩ nOffV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p1 (by simp [p1, BlockState.setReg])
        have hpm1 : p1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by simp [p1, BlockState.setReg, hpm]
        have hko1 : p1.regs .int [TILE_K] "k_offsets" = some kOffV := by simp [p1, hko]
        unfold stepStmt; simp only [evalOp, hE, hpm1, hko1, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p1.setReg "offsets" .int [TILE_N, TILE_K]); apply tile_ext; intro j; rcases j with ⟨j0, j1, ⟨⟩⟩
        simp only [offV, nOffV, kOffV, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.add, NumericDType.mul, TileShape.dropInsertedIndex]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add])]
      rw [stepStmts.cons_some (s' := p3) (by
        have hE : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) p2 =
            some (Tile.expandDim ⟨1, by simp⟩ nOffV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p2 (by simp [p2, p1, BlockState.setReg])
        have hko2 : p2.regs .int [TILE_K] "k_offsets" = some kOffV := by simp [p2, p1, hko]
        unfold stepStmt; simp only [evalOp, hE, hko2, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p2.setReg "mask" .bool [TILE_N, TILE_K]); apply tile_ext; intro j
        simp only [maskV, nOffV, kOffV, Tile.bop, Tile.cop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, ComparableDType.lt]
        congr 1
        · simp only [decide_eq_decide]; change (((step * TILE_N + j.1.val : Nat) : Int) < (N : Int)) ↔ _; omega
        · simp only [decide_eq_decide]; change (((pid_k * TILE_K + j.2.1.val : Nat) : Int) < (K : Int)) ↔ _; omega)]
      exact stepStmts.nil
    let u3₁ := mkPre3 u0₁; let u3₂ := mkPre3 u0₂
    have hP3_1 := hPre3 u0₁ (by simp [u0₁, BlockState.setReg]) (by simp [u0₁, BlockState.setReg, hPm]) (by simp [u0₁, BlockState.setReg, hKo])
    have hP3_2 := hPre3 u0₂ (by simp [u0₂, BlockState.setReg]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hPm]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hKo])
    have hAg3 : u3₁.AgreeOn _ u3₂ := ((hAg0.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    let natOffV : Tile .nat [TILE_N, TILE_K] :=
      ⟨fun j => pid_m * N * K + (step * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val)⟩
    have hNatOff : ∀ bs : BlockState, bs.regs .int [TILE_N, TILE_K] "offsets" = some offV →
        evalOp (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")) bs = some natOffV := by
      intro bs ho; unfold evalOp; simp only [evalOp, ho, Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro j; dsimp only [offV, natOffV]; exact Int.toNat_natCast _
    have hNegInf : ∀ bs : BlockState,
        evalOp (.broadcast .negInf [TILE_N, TILE_K]) bs = some ⟨fun _ => none⟩ := fun _ => by
      unfold evalOp; unfold evalOp; rfl
    obtain ⟨inpV, hInp1, hInp2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_N, TILE_K])
      (reg := input_ptr) (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
      (m := .ref .bool [TILE_N, TILE_K] "mask") (oth := .broadcast .negInf [TILE_N, TILE_K]) (pad := .zero)
      (ov := natOffV) (mv := maskV) (otv := ⟨fun _ => none⟩)
      (hNatOff u3₁ (by simp [u3₁, mkPre3, BlockState.setReg]))
      (hNatOff u3₂ (by simp [u3₂, mkPre3, BlockState.setReg]))
      (by simp [u3₁, mkPre3, BlockState.setReg]) (by simp [u3₂, mkPre3, BlockState.setReg])
      (hNegInf u3₁) (hNegInf u3₂)
      (fun j ha => by
        have ha' : step * TILE_N + j.1.val < N ∧ pid_k * TILE_K + j.2.1.val < K := by
          simpa [maskV, Bool.and_eq_true, decide_eq_true_eq] using ha
        exact hAg3.mem ⟨rfl, step * TILE_N + j.1.val, j.2.1.val, ha'.1, j.2.1.isLt, ha'.2, rfl⟩)
    let u4₁ := u3₁.setReg "inp" .real [TILE_N, TILE_K] inpV
    let u4₂ := u3₂.setReg "inp" .real [TILE_N, TILE_K] inpV
    have hAg4 : u4₁.AgreeOn _ u4₂ := hAg3.setReg _ _ _ inpV
    obtain ⟨mNewV, hMN1, hMN2, hAg5⟩ := stepStmt_assign_opaque_agree (d := .real) "m_new"
      (.maximumFloat .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "m") (.ref .real [TILE_N, TILE_K] "inp"))
      hAg4
      (evalOp_ex_maximumFloat (d := .real)
        ⟨mV, by simp [u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hM]⟩
        ⟨inpV, by simp [u4₁, BlockState.setReg]⟩)
    let u5₁ := u4₁.setReg "m_new" .real [TILE_N, TILE_K] mNewV
    let u5₂ := u4₂.setReg "m_new" .real [TILE_N, TILE_K] mNewV
    have hAg5' : u5₁.AgreeOn _ u5₂ := hAg5
    obtain ⟨alpV, hAlp1, hAlp2, hAg6⟩ := stepStmt_assign_opaque_agree (d := .real) "alpha"
      (.exp (.sub .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "m") (.ref .real [TILE_N, TILE_K] "m_new")))
      hAg5'
      (evalOp_ex_exp (evalOp_ex_sub
        ⟨mV, by simp [u5₁, u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hM]⟩
        ⟨mNewV, by simp [u5₁, BlockState.setReg]⟩))
    let u6₁ := u5₁.setReg "alpha" .real [TILE_N, TILE_K] alpV
    let u6₂ := u5₂.setReg "alpha" .real [TILE_N, TILE_K] alpV
    have hAg6' : u6₁.AgreeOn _ u6₂ := hAg6
    obtain ⟨zV1, hZ1, hZ2, hAg7⟩ := stepStmt_assign_opaque_agree (d := .real) "z"
      (.add .real Broadcast.nil.consSame.consSame
        (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "z") (.ref .real [TILE_N, TILE_K] "alpha"))
        (.exp (.sub .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "inp") (.ref .real [TILE_N, TILE_K] "m_new"))))
      hAg6'
      (evalOp_ex_add
        (evalOp_ex_mul ⟨zV, by simp [u6₁, u5₁, u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hZ]⟩ ⟨alpV, by simp [u6₁, BlockState.setReg]⟩)
        (evalOp_ex_exp (evalOp_ex_sub ⟨inpV, by simp [u6₁, u5₁, u4₁, BlockState.setReg]⟩ ⟨mNewV, by simp [u6₁, u5₁, BlockState.setReg]⟩)))
    let u7₁ := u6₁.setReg "z" .real [TILE_N, TILE_K] zV1
    let u7₂ := u6₂.setReg "z" .real [TILE_N, TILE_K] zV1
    have hAg7' : u7₁.AgreeOn _ u7₂ := hAg7
    let u8₁ := u7₁.setReg "m" .real [TILE_N, TILE_K] mNewV
    let u8₂ := u7₂.setReg "m" .real [TILE_N, TILE_K] mNewV
    have hAg8 : u8₁.AgreeOn _ u8₂ := hAg7'.setReg _ _ _ mNewV
    have hBody1 : stepStmts (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K) u0₁ = some u8₁ := by
      rw [← List.take_append_drop 3 (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K), stepStmts.append_some hP3_1]
      dsimp only [fgFwdNoninnerLoop1Body, List.drop]
      rw [stepStmts.cons_some (s' := u4₁) (by unfold stepStmt; rw [hInp1]; rfl)]
      rw [stepStmts.cons_some (s' := u5₁) hMN1]
      rw [stepStmts.cons_some (s' := u6₁) hAlp1]
      rw [stepStmts.cons_some (s' := u7₁) hZ1]
      rw [stepStmts.cons_some (s' := u8₁) (by simp [stepStmt, u8₁, u7₁, u6₁, u5₁, BlockState.setReg])]
      exact stepStmts.nil
    have hBody2 : stepStmts (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K) u0₂ = some u8₂ := by
      rw [← List.take_append_drop 3 (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K), stepStmts.append_some hP3_2]
      dsimp only [fgFwdNoninnerLoop1Body, List.drop]
      rw [stepStmts.cons_some (s' := u4₂) (by unfold stepStmt; rw [hInp2]; rfl)]
      rw [stepStmts.cons_some (s' := u5₂) hMN2]
      rw [stepStmts.cons_some (s' := u6₂) hAlp2]
      rw [stepStmts.cons_some (s' := u7₂) hZ2]
      rw [stepStmts.cons_some (s' := u8₂) (by simp [stepStmt, u8₂, u7₂, u6₂, u5₂, BlockState.setReg])]
      exact stepStmts.nil
    obtain ⟨F₁, F₂, mV', zV', hRec1, hRec2, hMem1, hMem2, hPmF, hKoF, hMF, hZF, hAgF⟩ :=
      ih (step + 1) (by omega) u8₁ u8₂ mNewV zV1 hAg8
        (by simp [u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hPm])
        (by simp [u8₁, u7₁, u6₁, u5₁, u4₁, u3₁, mkPre3, u0₁, hKo, kOffV])
        (by simp [u8₁, BlockState.setReg])
        (by simp [u8₁, u7₁, BlockState.setReg])
    have hStepAdd : (((step * TILE_N : Nat) : Int) + (TILE_N : Int)) = (((step + 1) * TILE_N : Nat) : Int) := by
      simp only [Nat.add_mul, Nat.one_mul, Int.natCast_add]
    have hS1 : stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₁] at hBody1; rw [hBody1, hStepAdd]; exact hRec1
    have hS2 : stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₂] at hBody2; rw [hBody2, hStepAdd]; exact hRec2
    exact ⟨F₁, F₂, mV', zV', hS1, hS2, hMem1, hMem2, hPmF, hKoF, hMF, hZF, hAgF⟩

private theorem fg_fwd_noninner_loop2_lockstep (output_ptr input_ptr : RegionName)
    (N K TILE_N TILE_K pid_m pid_k : Nat) (hTN : 0 < TILE_N)
    (mV zV : Tile .real [TILE_K]) :
    let q : Nat := (N + TILE_N - 1) / TILE_N
    let pm : Int := (q : Int) * (TILE_N : Int) - (TILE_N : Int)
    ∀ (rem step : Nat), rem = q - step → step ≤ q →
      ∀ (s₁ s₂ : BlockState),
        let kOffV : Tile .int [TILE_K] := ⟨fun j => ((pid_k * TILE_K + j.1.val : Nat) : Int)⟩
        s₁.AgreeOn (fun r o => fgFwdNoninnerRead input_ptr N K TILE_N TILE_K false pid_m pid_k (r, o) ∨
          (r = output_ptr ∧ ∃ n l, rem * TILE_N ≤ n ∧ n < N ∧ l < TILE_K ∧ pid_k * TILE_K + l < K ∧
            o = pid_m * N * K + n * K + (pid_k * TILE_K + l))) s₂ →
        s₁.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
        s₁.regs .int [TILE_K] "k_offsets" = some kOffV →
        s₁.regs .int [] "previous_multiple" = some (Tile.scalar pm) →
        s₁.regs .real [TILE_K] "m" = some mV →
        s₁.regs .real [TILE_K] "z" = some zV →
        ∃ F₁ F₂,
          stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K) s₁ = some F₁ ∧
          stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K) s₂ = some F₂ ∧
          BlockState.WriteWithin (fgFwdNoninnerOwn output_ptr N K TILE_N TILE_K false pid_m pid_k) s₁ F₁ ∧
          BlockState.WriteWithin (fgFwdNoninnerOwn output_ptr N K TILE_N TILE_K false pid_m pid_k) s₂ F₂ ∧
          F₁.AgreeOn (fun r o => fgFwdNoninnerRead input_ptr N K TILE_N TILE_K false pid_m pid_k (r, o) ∨
            fgFwdNoninnerOwn output_ptr N K TILE_N TILE_K false pid_m pid_k (r, o)) F₂ := by
  intro q pm rem
  induction rem with
  | zero =>
    intro step hrem hle s₁ s₂ kOffV hAg _ _ _ _ _
    have hGe : (N : Int) ≤ ((step * TILE_N : Nat) : Int) := by
      have h1 : N ≤ q * TILE_N := nat_le_cdiv_mul' N TILE_N hTN
      have h2 : q * TILE_N ≤ step * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      omega
    refine ⟨s₁, s₂, stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe,
      stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe, fun _ _ _ => rfl, fun _ _ _ => rfl,
      agreeOn_mono hAg fun r o ho => ?_⟩
    rcases ho with hRd | ⟨hr, n, l, hn, hl, hk, ho⟩
    · exact Or.inl hRd
    · exact Or.inr ⟨hr, n, l, by simp, hn, hl, hk, ho⟩
  | succ rem ih =>
    intro step hrem hle s₁ s₂ kOffV hAg hPm hKo hPrev hM hZ
    have hStepLt : step * TILE_N < N := by
      have hmul : (step + 1) * TILE_N ≤ q * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      have hdm : q * TILE_N ≤ N + TILE_N - 1 := by
        dsimp only [q]; rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
      simp only [Nat.add_mul, Nat.one_mul] at hmul; omega
    have hSubPm : pm - ((step * TILE_N : Nat) : Int) = ((rem * TILE_N : Nat) : Int) := by
      dsimp only [pm]
      have h1 : q = rem + step + 1 := by omega
      rw [h1]; push_cast; ring
    let u0₁ := s₁.setReg "start_n" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    let u0₂ := s₂.setReg "start_n" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg _ _ _ _
    let nOffV : Tile .int [TILE_N] := ⟨fun j => ((rem * TILE_N + j.1.val : Nat) : Int)⟩
    let offV : Tile .int [TILE_N, TILE_K] :=
      ⟨fun j => ((pid_m * N * K + (rem * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val) : Nat) : Int)⟩
    let maskV : Tile .bool [TILE_N, TILE_K] :=
      ⟨fun j => decide (rem * TILE_N + j.1.val < N) && decide (pid_k * TILE_K + j.2.1.val < K)⟩
    let mkPre3 (bs : BlockState) : BlockState :=
      ((bs.setReg "n_offsets" .int [TILE_N] nOffV).setReg "offsets" .int [TILE_N, TILE_K] offV).setReg
        "mask" .bool [TILE_N, TILE_K] maskV
    have hPre3 : ∀ bs : BlockState,
        bs.regs .int [] "start_n" = some (Tile.scalar ((step * TILE_N : Nat) : Int)) →
        bs.regs .int [] "previous_multiple" = some (Tile.scalar pm) →
        bs.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
        bs.regs .int [TILE_K] "k_offsets" = some kOffV →
        stepStmts ((fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K).take 3) bs = some (mkPre3 bs) := by
      intro bs hst hpr hpm hko
      dsimp only [fgFwdNoninnerLoop2Body, List.take, mkPre3]
      let p1 := bs.setReg "n_offsets" .int [TILE_N] nOffV
      let p2 := p1.setReg "offsets" .int [TILE_N, TILE_K] offV
      let p3 := p2.setReg "mask" .bool [TILE_N, TILE_K] maskV
      rw [stepStmts.cons_some (s' := p1) (by
        unfold stepStmt; simp only [evalOp, hst, hpr, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (bs.setReg "n_offsets" .int [TILE_N]); apply tile_ext; intro j
        simp only [nOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, NumericDType.sub, Int.ofNat_eq_natCast, hSubPm]; exact (Int.natCast_add _ _).symm)]
      rw [stepStmts.cons_some (s' := p2) (by
        have hE : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) p1 =
            some (Tile.expandDim ⟨1, by simp⟩ nOffV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p1 (by simp [p1, BlockState.setReg])
        have hpm1 : p1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by simp [p1, BlockState.setReg, hpm]
        have hko1 : p1.regs .int [TILE_K] "k_offsets" = some kOffV := by simp [p1, hko]
        unfold stepStmt; simp only [evalOp, hE, hpm1, hko1, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p1.setReg "offsets" .int [TILE_N, TILE_K]); apply tile_ext; intro j; rcases j with ⟨j0, j1, ⟨⟩⟩
        simp only [offV, nOffV, kOffV, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, NumericDType.add, NumericDType.mul, TileShape.dropInsertedIndex]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add])]
      rw [stepStmts.cons_some (s' := p3) (by
        have hE1 : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) p2 =
            some (Tile.expandDim ⟨1, by simp⟩ nOffV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ p2 (by simp [p2, p1, BlockState.setReg])
        have hE2 : evalOp (shape := [1, TILE_K]) (.expandDim (shape := [TILE_K]) ⟨0, by simp⟩ (.ref .int [TILE_K] "k_offsets")) p2 =
            some (Tile.expandDim ⟨0, by simp⟩ kOffV) :=
          evalOp_expandDim_eq ⟨0, by simp⟩ _ p2 (by simp [p2, p1, hko])
        unfold stepStmt; simp only [evalOp, hE1, hE2, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p2.setReg "mask" .bool [TILE_N, TILE_K]); apply tile_ext; intro j
        simp only [maskV, nOffV, kOffV, Tile.bop, Tile.cop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, ComparableDType.lt]
        congr 1
        · simp only [decide_eq_decide]; change (((rem * TILE_N + j.1.val : Nat) : Int) < (N : Int)) ↔ _; omega
        · simp only [decide_eq_decide]; change (((pid_k * TILE_K + j.2.1.val : Nat) : Int) < (K : Int)) ↔ _; omega)]
      exact stepStmts.nil
    let u3₁ := mkPre3 u0₁; let u3₂ := mkPre3 u0₂
    have hP3_1 := hPre3 u0₁ (by simp [u0₁, BlockState.setReg]) (by simp [u0₁, BlockState.setReg, hPrev])
      (by simp [u0₁, BlockState.setReg, hPm]) (by simp [u0₁, BlockState.setReg, hKo])
    have hP3_2 := hPre3 u0₂ (by simp [u0₂, BlockState.setReg]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hPrev])
      (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hPm]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hKo])
    have hAg3 : u3₁.AgreeOn _ u3₂ := ((hAg0.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    let natOffV : Tile .nat [TILE_N, TILE_K] :=
      ⟨fun j => pid_m * N * K + (rem * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val)⟩
    have hNatOff : ∀ bs : BlockState, bs.regs .int [TILE_N, TILE_K] "offsets" = some offV →
        evalOp (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")) bs = some natOffV := by
      intro bs ho; unfold evalOp; simp only [evalOp, ho, Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro j; dsimp only [offV, natOffV]; exact Int.toNat_natCast _
    have hNegInf : ∀ bs : BlockState,
        evalOp (.broadcast .negInf [TILE_N, TILE_K]) bs = some ⟨fun _ => none⟩ := fun _ => by
      unfold evalOp; unfold evalOp; rfl
    obtain ⟨inpV, hInp1, hInp2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_N, TILE_K])
      (reg := input_ptr) (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
      (m := .ref .bool [TILE_N, TILE_K] "mask") (oth := .broadcast .negInf [TILE_N, TILE_K]) (pad := .zero)
      (ov := natOffV) (mv := maskV) (otv := ⟨fun _ => none⟩)
      (hNatOff u3₁ (by simp [u3₁, mkPre3, BlockState.setReg]))
      (hNatOff u3₂ (by simp [u3₂, mkPre3, BlockState.setReg]))
      (by simp [u3₁, mkPre3, BlockState.setReg]) (by simp [u3₂, mkPre3, BlockState.setReg])
      (hNegInf u3₁) (hNegInf u3₂)
      (fun j ha => by
        have ha' : rem * TILE_N + j.1.val < N ∧ pid_k * TILE_K + j.2.1.val < K := by
          simpa [maskV, Bool.and_eq_true, decide_eq_true_eq] using ha
        exact hAg3.mem (Or.inl ⟨rfl, rem * TILE_N + j.1.val, j.2.1.val, ha'.1, j.2.1.isLt, ha'.2, rfl⟩))
    let u4₁ := u3₁.setReg "inp" .real [TILE_N, TILE_K] inpV
    let u4₂ := u3₂.setReg "inp" .real [TILE_N, TILE_K] inpV
    have hAg4 : u4₁.AgreeOn _ u4₂ := hAg3.setReg _ _ _ inpV
    obtain ⟨oV, hO1, hO2, hAg5⟩ := stepStmt_assign_opaque_agree (d := .real) "o"
      (.div .real Broadcast.nil.consSame.consR
        (.exp (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "inp")
          (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "m"))))
        (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "z")))
      hAg4
      (evalOp_ex_div
        (evalOp_ex_exp (evalOp_ex_sub
          ⟨inpV, by simp [u4₁, BlockState.setReg]⟩
          (evalOp_ex_expandDim ⟨0, by simp⟩ ⟨mV, by simp [u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hM]⟩)))
        (evalOp_ex_expandDim ⟨0, by simp⟩ ⟨zV, by simp [u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hZ]⟩))
    let u5₁ := u4₁.setReg "o" .real [TILE_N, TILE_K] oV
    let u5₂ := u4₂.setReg "o" .real [TILE_N, TILE_K] oV
    have hAg5' : u5₁.AgreeOn _ u5₂ := hAg5
    obtain ⟨u6₁, u6₂, hSt1, hSt2, hW1, hW2, hR6, hAg6⟩ := stepStmt_store_region_mask_agree_regs
      (dt := .real) (sh := [TILE_N, TILE_K])
      (reg := output_ptr) (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
      (val := .ref .real [TILE_N, TILE_K] "o") (m := .ref .bool [TILE_N, TILE_K] "mask")
      (ov := natOffV) (vv := oV) (mv := maskV)
      (own := fgFwdNoninnerOwn output_ptr N K TILE_N TILE_K false pid_m pid_k) hAg5'
      (by simp [u5₁, BlockState.setReg]) (by simp [u5₂, BlockState.setReg])
      (by simp [u5₁, u4₁, u3₁, mkPre3, BlockState.setReg]) (by simp [u5₂, u4₂, u3₂, mkPre3, BlockState.setReg])
      (hNatOff u5₁ (by simp [u5₁, u4₁, u3₁, mkPre3, BlockState.setReg]))
      (hNatOff u5₂ (by simp [u5₂, u4₂, u3₂, mkPre3, BlockState.setReg]))
      (fun j ha => by
        have ha' : rem * TILE_N + j.1.val < N ∧ pid_k * TILE_K + j.2.1.val < K := by
          simpa [maskV, Bool.and_eq_true, decide_eq_true_eq] using ha
        exact ⟨rfl, rem * TILE_N + j.1.val, j.2.1.val, ha'.1, j.2.1.isLt, ha'.2, rfl⟩)
    have hBody1 : stepStmts (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K) u0₁ = some u6₁ := by
      rw [← List.take_append_drop 3 (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K), stepStmts.append_some hP3_1]
      dsimp only [fgFwdNoninnerLoop2Body, List.drop]
      rw [stepStmts.cons_some (s' := u4₁) (by unfold stepStmt; rw [hInp1]; rfl)]
      rw [stepStmts.cons_some (s' := u5₁) hO1]
      rw [stepStmts.cons_some (s' := u6₁) hSt1]
      exact stepStmts.nil
    have hBody2 : stepStmts (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K) u0₂ = some u6₂ := by
      rw [← List.take_append_drop 3 (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K), stepStmts.append_some hP3_2]
      dsimp only [fgFwdNoninnerLoop2Body, List.drop]
      rw [stepStmts.cons_some (s' := u4₂) (by unfold stepStmt; rw [hInp2]; rfl)]
      rw [stepStmts.cons_some (s' := u5₂) hO2]
      rw [stepStmts.cons_some (s' := u6₂) hSt2]
      exact stepStmts.nil
    have hAg6' : u6₁.AgreeOn (fun r o => fgFwdNoninnerRead input_ptr N K TILE_N TILE_K false pid_m pid_k (r, o) ∨
        (r = output_ptr ∧ ∃ n l, rem * TILE_N ≤ n ∧ n < N ∧ l < TILE_K ∧ pid_k * TILE_K + l < K ∧
          o = pid_m * N * K + n * K + (pid_k * TILE_K + l))) u6₂ :=
      agreeOn_mono hAg6 fun r o ho => by
        rcases ho with hRd | ⟨hr, n, l, hnLo, hnN, hl, hk, ho⟩
        · exact Or.inl (Or.inl hRd)
        · by_cases hGe : (rem + 1) * TILE_N ≤ n
          · exact Or.inl (Or.inr ⟨hr, n, l, hGe, hnN, hl, hk, ho⟩)
          · have hlt : n - rem * TILE_N < TILE_N := by simp only [Nat.add_mul, Nat.one_mul] at hGe; omega
            have hEqN : rem * TILE_N + (n - rem * TILE_N) = n := by omega
            refine Or.inr ⟨⟨⟨n - rem * TILE_N, hlt⟩, ⟨l, hl⟩, PUnit.unit⟩, ?_, hr, ?_⟩
            · simp [maskV, hEqN, hnN, hk]
            · simp [natOffV, hEqN, ho]
    obtain ⟨F₁, F₂, hRec1, hRec2, hRW1, hRW2, hAgF⟩ :=
      ih (step + 1) (by omega) (by omega) u6₁ u6₂ hAg6'
        (by rw [hR6]; simp [u5₁, u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hPm])
        (by rw [hR6]; simp [u5₁, u4₁, u3₁, mkPre3, u0₁, hKo, kOffV])
        (by rw [hR6]; simp [u5₁, u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hPrev])
        (by rw [hR6]; simp [u5₁, u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hM])
        (by rw [hR6]; simp [u5₁, u4₁, u3₁, mkPre3, u0₁, BlockState.setReg, hZ])
    have hStepAdd : (((step * TILE_N : Nat) : Int) + (TILE_N : Int)) = (((step + 1) * TILE_N : Nat) : Int) := by
      simp only [Nat.add_mul, Nat.one_mul, Int.natCast_add]
    have hS1 : stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₁] at hBody1; rw [hBody1, hStepAdd]; exact hRec1
    have hS2 : stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₂] at hBody2; rw [hBody2, hStepAdd]; exact hRec2
    refine ⟨F₁, F₂, hS1, hS2,
      fun r o hnot => (hW1 r o hnot).trans (hRW1 r o hnot),
      fun r o hnot => (hW2 r o hnot).trans (hRW2 r o hnot), hAgF⟩

/-- Full structural `GridStructural` theorem for `softmax_flaggems` `forward_noninner`
(both `ONE_TILE_PER_CTA = true` and `false`). -/
private theorem fg_noninner_offset_inBounds {M N K TILE_K G_m G_k : Nat}
    (hGm : G_m ≤ M) (idx : GridIndex ⟨[G_m, G_k]⟩) {n l : Nat} (hn : n < N) (hk : idx.toPids 1 * TILE_K + l < K) :
    idx.toPids 0 * N * K + n * K + (idx.toPids 1 * TILE_K + l) < M * N * K := by
  have hmLt : idx.toPids 0 < M := lt_of_lt_of_le (grid2_pid0_lt idx) hGm
  have hnS : (n + 1) * K ≤ N * K := Nat.mul_le_mul_right K hn
  rw [Nat.add_mul, Nat.one_mul] at hnS
  have hmS : (idx.toPids 0 + 1) * (N * K) ≤ M * (N * K) := Nat.mul_le_mul_right (N * K) hmLt
  rw [Nat.add_mul, Nat.one_mul] at hmS
  rw [Nat.mul_assoc M N K, Nat.mul_assoc (idx.toPids 0) N K]
  omega

/-- Row 7 (`softmax_flaggems` forward noninner): every written cell lies in `output_ptr` within `[0, M * N * K)`. -/
theorem softmax_flaggems_forward_noninner_foot_inBounds
    (output_ptr : RegionName) (M N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool) (G_m G_k : Nat)
    (hGm : G_m ≤ M) (idx : GridIndex ⟨[G_m, G_k]⟩) (r : RegionName) (o : Nat)
    (ha : fgFwdNoninnerOwn output_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1) (r, o)) :
    o < regionAlloc output_ptr (M * N * K) r := by
  rcases ha with ⟨rfl, n, l, hn, _, hk, rfl⟩
  have hn' : n < N := by cases ONE_TILE_PER_CTA; exact hn; exact lt_of_lt_of_le hn (Nat.min_le_right _ _)
  simp only [regionAlloc, ↓reduceIte]
  exact fg_noninner_offset_inBounds hGm idx hn' hk

theorem softmax_flaggems_forward_noninner_structural
    (output_ptr input_ptr : RegionName) (M N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool)
    (G_m G_k : Nat) (hTN : 0 < TILE_N) (hGm : G_m ≤ M) (s : BlockState) :
    GridStructural (forward_noninner output_ptr input_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA).toAlgKernel
      ⟨[G_m, G_k]⟩
      (fun idx => fgFwdNoninnerOwn output_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1))
      (fun idx => fgFwdNoninnerRead input_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1))
      (regionAlloc output_ptr (M * N * K)) s := by
  let kn := (forward_noninner output_ptr input_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G_m, G_k]⟩),
      ProgramStructural kn
        (fgFwdNoninnerOwn output_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1))
        (fgFwdNoninnerRead input_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1))
        (st.withGridIndex idx) := by
    intro st idx
    apply ProgramStructural.ofLockstep
    intro st₁ st₂ hAg hpids _ _ _
    let pid_m := idx.toPids 0; let pid_k := idx.toPids 1
    have hp0 : st₁.pids 0 = pid_m := by rw [hpids]; rfl
    have hp1 : st₁.pids 1 = pid_k := by rw [hpids]; rfl
    let kOffV : Tile .int [TILE_K] := ⟨fun j => ((pid_k * TILE_K + j.1.val : Nat) : Int)⟩
    let mkInit3 (bs : BlockState) : BlockState :=
      ((bs.setReg "pid_k" .int [] (Tile.scalar (pid_k : Int))).setReg
        "pid_m" .int [] (Tile.scalar (pid_m : Int))).setReg
        "k_offsets" .int [TILE_K] kOffV
    have hPre3 : ∀ bs : BlockState, bs.pids 0 = pid_m → bs.pids 1 = pid_k →
        stepStmts (kn.body.take 3) bs = some (mkInit3 bs) := by
      intro bs h0 h1
      dsimp only [kn, forward_noninner, forward_noninner_kernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take, mkInit3]
      let p1 := bs.setReg "pid_k" .int [] (Tile.scalar (pid_k : Int))
      let p2 := p1.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))
      let p3 := p2.setReg "k_offsets" .int [TILE_K] kOffV
      rw [stepStmts.cons_some (s' := p1) (by simp [stepStmt, evalOp, h1, p1])]
      rw [stepStmts.cons_some (s' := p2) (by simp [stepStmt, evalOp, h0, p2, p1])]
      rw [stepStmts.cons_some (s' := p3) (by
        have hpk2 : p2.regs .int [] "pid_k" = some (Tile.scalar (pid_k : Int)) := by simp [p2, p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hpk2, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p2.setReg "k_offsets" .int [TILE_K]); apply tile_ext; intro j
        simp only [kOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add])]
      exact stepStmts.nil
    let s3₁ := mkInit3 st₁; let s3₂ := mkInit3 st₂
    have hP3_1 := hPre3 st₁ hp0 hp1
    have hP3_2 := hPre3 st₂ (by rw [← hAg.pids]; exact hp0) (by rw [← hAg.pids]; exact hp1)
    have hAg3 : s3₁.AgreeOn _ s3₂ := ((hAg.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    rcases (by cases ONE_TILE_PER_CTA <;> simp : ONE_TILE_PER_CTA = true ∨ ONE_TILE_PER_CTA = false) with rfl | rfl
    ·
      let nOffV : Tile .int [TILE_N] := ⟨fun j => (j.1.val : Int)⟩
      let offV : Tile .int [TILE_N, TILE_K] :=
        ⟨fun j => ((pid_m * N * K + j.1.val * K + (pid_k * TILE_K + j.2.1.val) : Nat) : Int)⟩
      let maskV : Tile .bool [TILE_N, TILE_K] :=
        ⟨fun j => decide (j.1.val < N) && decide (pid_k * TILE_K + j.2.1.val < K)⟩
      let inPtrV : Tile .ptr [TILE_N, TILE_K] :=
        ⟨fun j => (input_ptr, pid_m * N * K + j.1.val * K + (pid_k * TILE_K + j.2.1.val))⟩
      let outPtrV : Tile .ptr [TILE_N, TILE_K] :=
        ⟨fun j => (output_ptr, pid_m * N * K + j.1.val * K + (pid_k * TILE_K + j.2.1.val))⟩
      let mkT4 (bs : BlockState) : BlockState :=
        (((bs.setReg "n_offsets" .int [TILE_N] nOffV).setReg "offset" .int [TILE_N, TILE_K] offV).setReg
          "mask" .bool [TILE_N, TILE_K] maskV).setReg "input_ptrs" .ptr [TILE_N, TILE_K] inPtrV
      let tBranch : List Stmt :=
        [ .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
        , .assign .int [TILE_N, TILE_K] "offset"
            (.add .int Broadcast.nil.consL.leadR
              (.add .int Broadcast.scalarL
                (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
                (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) (.constInt (K : Int))))
              (.ref .int [TILE_K] "k_offsets"))
        , .assign .bool [TILE_N, TILE_K] "mask"
            (.boolAnd Broadcast.nil.consL.leadR
              (.lt ComparableDType.int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) (.constInt (N : Int)))
              (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_K] "k_offsets") (.constInt (K : Int))))
        , .assign .ptr [TILE_N, TILE_K] "input_ptrs"
            (.ptrAdd Broadcast.scalarL (.ptrBase input_ptr) (.castIntToNat (.ref .int [TILE_N, TILE_K] "offset")))
        , .assign .real [TILE_N, TILE_K] "inp"
            (.load .real (.ptr (.ref .ptr [TILE_N, TILE_K] "input_ptrs"))
              (.maskOther (.ref .bool [TILE_N, TILE_K] "mask") (.broadcast .negInf [TILE_N, TILE_K])))
        , .assign .real [TILE_K] "m" (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "inp"))
        , .assign .real [TILE_N, TILE_K] "e"
            (.exp (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "inp")
              (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "m"))))
        , .assign .real [TILE_K] "z" (.reduceSum ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "e"))
        , .assign .real [TILE_N, TILE_K] "out"
            (.div .real Broadcast.nil.consSame.leadR (.ref .real [TILE_N, TILE_K] "e") (.ref .real [TILE_K] "z"))
        , .assign .ptr [TILE_N, TILE_K] "output_ptrs"
            (.ptrAdd Broadcast.scalarL (.ptrBase output_ptr) (.castIntToNat (.ref .int [TILE_N, TILE_K] "offset")))
        , .store .real [TILE_N, TILE_K] (.ptr (.ref .ptr [TILE_N, TILE_K] "output_ptrs"))
            (.ref .real [TILE_N, TILE_K] "out") (.mask (.ref .bool [TILE_N, TILE_K] "mask")) ]
      have hT4 : ∀ bs : BlockState,
          bs.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          bs.regs .int [TILE_K] "k_offsets" = some kOffV →
          stepStmts (tBranch.take 4) bs = some (mkT4 bs) := by
        intro bs hpm hko
        dsimp only [tBranch, List.take, mkT4]
        let p1 := bs.setReg "n_offsets" .int [TILE_N] nOffV
        let p2 := p1.setReg "offset" .int [TILE_N, TILE_K] offV
        let p3 := p2.setReg "mask" .bool [TILE_N, TILE_K] maskV
        let p4 := p3.setReg "input_ptrs" .ptr [TILE_N, TILE_K] inPtrV
        rw [stepStmts.cons_some (s' := p1) (by unfold stepStmt; simp [evalOp, p1, nOffV])]
        rw [stepStmts.cons_some (s' := p2) (by
          have hE : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) p1 =
              some (Tile.expandDim ⟨1, by simp⟩ nOffV) :=
            evalOp_expandDim_eq ⟨1, by simp⟩ _ p1 (by simp [p1, BlockState.setReg])
          have hpm1 : p1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by simp [p1, BlockState.setReg, hpm]
          have hko1 : p1.regs .int [TILE_K] "k_offsets" = some kOffV := by simp [p1, hko]
          unfold stepStmt; simp only [evalOp, hE, hpm1, hko1, Bind.bind, Option.bind, Option.some.injEq]
          apply congrArg (p1.setReg "offset" .int [TILE_N, TILE_K]); apply tile_ext; intro j; rcases j with ⟨j0, j1, ⟨⟩⟩
          simp only [offV, nOffV, kOffV, Tile.bop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, NumericDType.add, NumericDType.mul, TileShape.dropInsertedIndex]
          rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add])]
        rw [stepStmts.cons_some (s' := p3) (by
          have hE : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩ (.ref .int [TILE_N] "n_offsets")) p2 =
              some (Tile.expandDim ⟨1, by simp⟩ nOffV) :=
            evalOp_expandDim_eq ⟨1, by simp⟩ _ p2 (by simp [p2, p1, BlockState.setReg])
          have hko2 : p2.regs .int [TILE_K] "k_offsets" = some kOffV := by simp [p2, p1, hko]
          unfold stepStmt; simp only [evalOp, hE, hko2, Bind.bind, Option.bind, Option.some.injEq]
          apply congrArg (p2.setReg "mask" .bool [TILE_N, TILE_K]); apply tile_ext; intro j
          simp only [maskV, nOffV, kOffV, Tile.bop, Tile.cop, Tile.expandDim, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, ComparableDType.lt]
          congr 1
          · simp only [decide_eq_decide]; change ((j.1.val : Int) < (N : Int)) ↔ _; omega
          · simp only [decide_eq_decide]; change (((pid_k * TILE_K + j.2.1.val : Nat) : Int) < (K : Int)) ↔ _; omega)]
        rw [stepStmts.cons_some (s' := p4) (by
          have ho3 : p3.regs .int [TILE_N, TILE_K] "offset" = some offV := by simp [p3, p2, BlockState.setReg]
          unfold stepStmt; simp only [evalOp, ho3, Bind.bind, Option.bind, Option.some.injEq]
          apply congrArg (p3.setReg "input_ptrs" .ptr [TILE_N, TILE_K]); apply tile_ext; intro j
          simp only [inPtrV, offV, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Region.cast, Nat.zero_add, Int.toNat_natCast])]
        exact stepStmts.nil
      let t4₁ := mkT4 s3₁; let t4₂ := mkT4 s3₂
      have hT4_1 := hT4 s3₁ (by simp [s3₁, mkInit3, BlockState.setReg]) (by simp [s3₁, mkInit3, BlockState.setReg])
      have hT4_2 := hT4 s3₂ (by simp [s3₂, mkInit3, BlockState.setReg]) (by simp [s3₂, mkInit3, BlockState.setReg])
      have hAgT4 : t4₁.AgreeOn _ t4₂ := (((hAg3.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      have hNegInf : ∀ bs : BlockState,
          evalOp (.broadcast .negInf [TILE_N, TILE_K]) bs = some ⟨fun _ => none⟩ := fun _ => by
        unfold evalOp; unfold evalOp; rfl
      obtain ⟨inpV, hInp1, hInp2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [TILE_N, TILE_K])
        (ptr := .ref .ptr [TILE_N, TILE_K] "input_ptrs") (m := .ref .bool [TILE_N, TILE_K] "mask")
        (oth := .broadcast .negInf [TILE_N, TILE_K]) (pad := .zero)
        (pv := inPtrV) (mv := maskV) (ov := ⟨fun _ => none⟩)
        (by simp [t4₁, mkT4, BlockState.setReg]) (by simp [t4₂, mkT4, BlockState.setReg])
        (by simp [t4₁, mkT4, BlockState.setReg]) (by simp [t4₂, mkT4, BlockState.setReg])
        (hNegInf t4₁) (hNegInf t4₂)
        (fun j ha => by
          have ha' : j.1.val < N ∧ pid_k * TILE_K + j.2.1.val < K := by
            simpa [maskV, Bool.and_eq_true, decide_eq_true_eq] using ha
          exact hAgT4.mem ⟨rfl, j.1.val, j.2.1.val, lt_min j.1.isLt ha'.1, j.2.1.isLt, ha'.2, rfl⟩)
      let t5₁ := t4₁.setReg "inp" .real [TILE_N, TILE_K] inpV
      let t5₂ := t4₂.setReg "inp" .real [TILE_N, TILE_K] inpV
      have hAgT5 : t5₁.AgreeOn _ t5₂ := hAgT4.setReg _ _ _ inpV
      obtain ⟨mV, hM1, hM2, hAgT6⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := [TILE_K]) "m"
        (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "inp")) hAgT5
        (evalOp_ex_reduceMax ⟨0, by simp⟩ false (by simpa [TileShape.axisDim] using hTN) ⟨inpV, by simp [t5₁, BlockState.setReg]⟩)
      let t6₁ := t5₁.setReg "m" .real [TILE_K] mV; let t6₂ := t5₂.setReg "m" .real [TILE_K] mV
      have hAgT6' : t6₁.AgreeOn _ t6₂ := hAgT6
      obtain ⟨eV, hE1, hE2, hAgT7⟩ := stepStmt_assign_opaque_agree (d := .real) "e"
        (.exp (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "inp")
          (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "m")))) hAgT6'
        (evalOp_ex_exp (evalOp_ex_sub ⟨inpV, by simp [t6₁, t5₁, BlockState.setReg]⟩
          (evalOp_ex_expandDim ⟨0, by simp⟩ ⟨mV, by simp [t6₁, BlockState.setReg]⟩)))
      let t7₁ := t6₁.setReg "e" .real [TILE_N, TILE_K] eV; let t7₂ := t6₂.setReg "e" .real [TILE_N, TILE_K] eV
      have hAgT7' : t7₁.AgreeOn _ t7₂ := hAgT7
      obtain ⟨zV, hZ1, hZ2, hAgT8⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := [TILE_K]) "z"
        (.reduceSum ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "e")) hAgT7'
        (evalOp_ex_reduceSum ⟨0, by simp⟩ false ⟨eV, by simp [t7₁, BlockState.setReg]⟩)
      let t8₁ := t7₁.setReg "z" .real [TILE_K] zV; let t8₂ := t7₂.setReg "z" .real [TILE_K] zV
      have hAgT8' : t8₁.AgreeOn _ t8₂ := hAgT8
      obtain ⟨outV, hOut1, hOut2, hAgT9⟩ := stepStmt_assign_opaque_agree (d := .real) "out"
        (.div .real Broadcast.nil.consSame.leadR (.ref .real [TILE_N, TILE_K] "e") (.ref .real [TILE_K] "z")) hAgT8'
        (evalOp_ex_div ⟨eV, by simp [t8₁, t7₁, BlockState.setReg]⟩ ⟨zV, by simp [t8₁, BlockState.setReg]⟩)
      let t9₁ := t8₁.setReg "out" .real [TILE_N, TILE_K] outV; let t9₂ := t8₂.setReg "out" .real [TILE_N, TILE_K] outV
      have hAgT9' : t9₁.AgreeOn _ t9₂ := hAgT9
      let t10₁ := t9₁.setReg "output_ptrs" .ptr [TILE_N, TILE_K] outPtrV
      let t10₂ := t9₂.setReg "output_ptrs" .ptr [TILE_N, TILE_K] outPtrV
      have hAgT10 : t10₁.AgreeOn _ t10₂ := hAgT9'.setReg _ _ _ outPtrV
      have hOutPtrStep : ∀ bs : BlockState, bs.regs .int [TILE_N, TILE_K] "offset" = some offV →
          stepStmt (.assign .ptr [TILE_N, TILE_K] "output_ptrs"
            (.ptrAdd Broadcast.scalarL (.ptrBase output_ptr) (.castIntToNat (.ref .int [TILE_N, TILE_K] "offset")))) bs =
            some (bs.setReg "output_ptrs" .ptr [TILE_N, TILE_K] outPtrV) := by
        intro bs ho; unfold stepStmt; simp only [evalOp, ho, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (bs.setReg "output_ptrs" .ptr [TILE_N, TILE_K]); apply tile_ext; intro j
        simp only [outPtrV, offV, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Region.cast, Nat.zero_add, Int.toNat_natCast]
      obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, _, hAgF⟩ := stepStmt_store_ptr_mask_agree
        (dt := .real) (sh := [TILE_N, TILE_K])
        (ptr := .ref .ptr [TILE_N, TILE_K] "output_ptrs") (val := .ref .real [TILE_N, TILE_K] "out")
        (m := .ref .bool [TILE_N, TILE_K] "mask")
        (pv := outPtrV) (vv := outV) (mv := maskV)
        (own := fgFwdNoninnerOwn output_ptr N K TILE_N TILE_K true pid_m pid_k) hAgT10
        (by simp [t10₁, t9₁, BlockState.setReg]) (by simp [t10₂, t9₂, BlockState.setReg])
        (by simp [t10₁, t9₁, t8₁, t7₁, t6₁, t5₁, t4₁, mkT4, BlockState.setReg])
        (by simp [t10₂, t9₂, t8₂, t7₂, t6₂, t5₂, t4₂, mkT4, BlockState.setReg])
        (by simp [t10₁, BlockState.setReg]) (by simp [t10₂, BlockState.setReg])
        (fun j ha => by
          have ha' : j.1.val < N ∧ pid_k * TILE_K + j.2.1.val < K := by
            simpa [maskV, Bool.and_eq_true, decide_eq_true_eq] using ha
          exact ⟨rfl, j.1.val, j.2.1.val, lt_min j.1.isLt ha'.1, j.2.1.isLt, ha'.2, rfl⟩)
      have hTB1 : stepStmts tBranch s3₁ = some F₁ := by
        rw [← List.take_append_drop 4 tBranch, stepStmts.append_some hT4_1]
        dsimp only [tBranch, List.drop]
        rw [stepStmts.cons_some (s' := t5₁) (by unfold stepStmt; rw [hInp1]; rfl)]
        rw [stepStmts.cons_some (s' := t6₁) hM1, stepStmts.cons_some (s' := t7₁) hE1]
        rw [stepStmts.cons_some (s' := t8₁) hZ1, stepStmts.cons_some (s' := t9₁) hOut1]
        rw [stepStmts.cons_some (s' := t10₁) (hOutPtrStep t9₁ (by simp [t9₁, t8₁, t7₁, t6₁, t5₁, t4₁, mkT4, BlockState.setReg]))]
        rw [stepStmts.cons_some (s' := F₁) hSt1, stepStmts.nil]
      have hTB2 : stepStmts tBranch s3₂ = some F₂ := by
        rw [← List.take_append_drop 4 tBranch, stepStmts.append_some hT4_2]
        dsimp only [tBranch, List.drop]
        rw [stepStmts.cons_some (s' := t5₂) (by unfold stepStmt; rw [hInp2]; rfl)]
        rw [stepStmts.cons_some (s' := t6₂) hM2, stepStmts.cons_some (s' := t7₂) hE2]
        rw [stepStmts.cons_some (s' := t8₂) hZ2, stepStmts.cons_some (s' := t9₂) hOut2]
        rw [stepStmts.cons_some (s' := t10₂) (hOutPtrStep t9₂ (by simp [t9₂, t8₂, t7₂, t6₂, t5₂, t4₂, mkT4, BlockState.setReg]))]
        rw [stepStmts.cons_some (s' := F₂) hSt2, stepStmts.nil]
      have hStitch : ∀ bs s3 F, stepStmts (kn.body.take 3) bs = some s3 →
          stepStmts tBranch s3 = some F → exec kn bs = some F := by
        intro bs s3 F hp htb
        change stepStmts kn.body bs = some F
        rw [← List.take_append_drop 3 kn.body, stepStmts.append_some hp]
        obtain ⟨eb, hD⟩ : ∃ eb, kn.body.drop 3 = [.ifThenElse (.constBool true) tBranch eb] := ⟨_, rfl⟩
        rw [hD, stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp])]; exact htb), stepStmts.nil]
      refine ⟨F₁, F₂, hStitch st₁ s3₁ F₁ hP3_1 hTB1, hStitch st₂ s3₂ F₂ hP3_2 hTB2, hW1, hW2,
        agreeOn_mono hAgF fun r o ho => ?_⟩
      rcases ho with ⟨hr, n, l, hn, hl, hk, ho⟩
      have hltN : n < TILE_N := lt_of_lt_of_le hn (Nat.min_le_left _ _)
      have hltN' : n < N := lt_of_lt_of_le hn (Nat.min_le_right _ _)
      exact Or.inr ⟨⟨⟨n, hltN⟩, ⟨l, hl⟩, PUnit.unit⟩, by simpa [maskV, pid_k] using And.intro hltN' hk, Prod.ext hr.symm ho.symm⟩
    ·
      let m0V : Tile .real [TILE_N, TILE_K] := ⟨fun _ => some (-340282346638528859811704183484516925440.0)⟩
      let z0V : Tile .real [TILE_N, TILE_K] := ⟨fun _ => some 0.0⟩
      let e2₁ := (s3₁.setReg "m" .real [TILE_N, TILE_K] m0V).setReg "z" .real [TILE_N, TILE_K] z0V
      let e2₂ := (s3₂.setReg "m" .real [TILE_N, TILE_K] m0V).setReg "z" .real [TILE_N, TILE_K] z0V
      have hAgE2 : e2₁.AgreeOn _ e2₂ := (hAg3.setReg _ _ _ m0V).setReg _ _ _ z0V
      obtain ⟨e3₁, e3₂, m1V, z1V, hL1_1, hL1_2, hMem1, hMem2, hPm3, hKo3, hM3, hZ3, hAgE3⟩ :=
        fg_fwd_noninner_loop1_lockstep input_ptr N K TILE_N TILE_K pid_m pid_k hTN
          ((N + TILE_N - 1) / TILE_N) 0 (Nat.sub_zero _).symm e2₁ e2₂ m0V z0V hAgE2
          (by simp [e2₁, s3₁, mkInit3]) (by simp [e2₁, s3₁, mkInit3, kOffV])
          (by simp [e2₁]) (by simp [e2₁])
      obtain ⟨mRedV, hMR1, hMR2, hAgE4⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := [TILE_K]) "m_reduced"
        (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "m")) hAgE3
        (evalOp_ex_reduceMax ⟨0, by simp⟩ false (by simpa [TileShape.axisDim] using hTN) ⟨m1V, by simp [hM3]⟩)
      let e4₁ := e3₁.setReg "m_reduced" .real [TILE_K] mRedV; let e4₂ := e3₂.setReg "m_reduced" .real [TILE_K] mRedV
      have hAgE4' : e4₁.AgreeOn _ e4₂ := hAgE4
      obtain ⟨zRedV, hZR1, hZR2, hAgE5⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := [TILE_K]) "z"
        (.reduceSum ⟨0, by simp⟩ false
          (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "z")
            (.exp (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "m")
              (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "m_reduced")))))) hAgE4'
        (evalOp_ex_reduceSum (sh := [TILE_N, TILE_K]) ⟨0, by simp⟩ false (evalOp_ex_mul
          ⟨z1V, by simp [e4₁, BlockState.setReg, hZ3]⟩
          (evalOp_ex_exp (evalOp_ex_sub ⟨m1V, by simp [e4₁, BlockState.setReg, hM3]⟩
            (evalOp_ex_expandDim ⟨0, by simp⟩ ⟨mRedV, by simp [e4₁, BlockState.setReg]⟩)))))
      let e5₁ := e4₁.setReg "z" .real [TILE_K] zRedV; let e5₂ := e4₂.setReg "z" .real [TILE_K] zRedV
      have hAgE5' : e5₁.AgreeOn _ e5₂ := hAgE5
      let e6₁ := e5₁.setReg "m" .real [TILE_K] mRedV; let e6₂ := e5₂.setReg "m" .real [TILE_K] mRedV
      have hAgE6 : e6₁.AgreeOn _ e6₂ := hAgE5'.setReg _ _ _ mRedV
      let q : Nat := (N + TILE_N - 1) / TILE_N
      let pm : Int := (q : Int) * (TILE_N : Int) - (TILE_N : Int)
      let e10₁ := (((e6₁.setReg "__veritile_statement_jit_0" .int [] (Tile.scalar (N : Int))).setReg
        "__veritile_statement_jit_1" .nat [] (Tile.scalar TILE_N)).setReg
        "__veritile_statement_jit_2" .int [] (Tile.scalar pm)).setReg "previous_multiple" .int [] (Tile.scalar pm)
      let e10₂ := (((e6₂.setReg "__veritile_statement_jit_0" .int [] (Tile.scalar (N : Int))).setReg
        "__veritile_statement_jit_1" .nat [] (Tile.scalar TILE_N)).setReg
        "__veritile_statement_jit_2" .int [] (Tile.scalar pm)).setReg "previous_multiple" .int [] (Tile.scalar pm)
      have hPrev1 := fg_prev_multiple_of_eval "__veritile_statement_jit_0" "__veritile_statement_jit_1"
        "__veritile_statement_jit_2" (by decide) N TILE_N hTN e6₁
      have hPrev2 := fg_prev_multiple_of_eval "__veritile_statement_jit_0" "__veritile_statement_jit_1"
        "__veritile_statement_jit_2" (by decide) N TILE_N hTN e6₂
      have hAgE10 : e10₁.AgreeOn (fun r o => fgFwdNoninnerRead input_ptr N K TILE_N TILE_K false pid_m pid_k (r, o) ∨
          (r = output_ptr ∧ ∃ n l, q * TILE_N ≤ n ∧ n < N ∧ l < TILE_K ∧ pid_k * TILE_K + l < K ∧
            o = pid_m * N * K + n * K + (pid_k * TILE_K + l))) e10₂ := by
        have hB : e6₁.AgreeOn (fun r o => fgFwdNoninnerRead input_ptr N K TILE_N TILE_K false pid_m pid_k (r, o) ∨
            (r = output_ptr ∧ ∃ n l, q * TILE_N ≤ n ∧ n < N ∧ l < TILE_K ∧ pid_k * TILE_K + l < K ∧
              o = pid_m * N * K + n * K + (pid_k * TILE_K + l))) e6₂ :=
          agreeOn_mono hAgE6 fun r o ho => by
            rcases ho with h | ⟨_, n, _, hge, hn, _⟩
            · exact h
            · have := nat_le_cdiv_mul' N TILE_N hTN; dsimp only [q] at hge; omega
        exact (((hB.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨F₁, F₂, hL2_1, hL2_2, hW1, hW2, hAgF⟩ :=
        fg_fwd_noninner_loop2_lockstep output_ptr input_ptr N K TILE_N TILE_K pid_m pid_k hTN mRedV zRedV
          q 0 (Nat.sub_zero _).symm (Nat.zero_le q) e10₁ e10₂ hAgE10
          (by simp [e10₁, e6₁, e5₁, e4₁, hPm3])
          (by simp [e10₁, e6₁, e5₁, e4₁, hKo3])
          (by simp [e10₁, pm, q])
          (by simp [e10₁, e6₁])
          (by simp [e10₁, e6₁, e5₁])
      let eBranch : List Stmt :=
        [ .assign .real [TILE_N, TILE_K] "m" (.full [TILE_N, TILE_K] (.const (-340282346638528859811704183484516925440.0)))
        , .assign .real [TILE_N, TILE_K] "z" (.full [TILE_N, TILE_K] (.const 0.0))
        , .forRangeInt "start_n" (.castNatToInt (.constNat 0)) (.constInt (N : Int)) (.constNat TILE_N)
            (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K)
        , .assign .real [TILE_K] "m_reduced" (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "m"))
        , .assign .real [TILE_K] "z"
            (.reduceSum ⟨0, by simp⟩ false
              (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "z")
                (.exp (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "m")
                  (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "m_reduced"))))))
        , .assign .real [TILE_K] "m" (.ref .real [TILE_K] "m_reduced") ] ++
        fgPrevMultipleStmts "__veritile_statement_jit_0" "__veritile_statement_jit_1" "__veritile_statement_jit_2" N TILE_N ++
        [ .forRangeInt "start_n" (.castNatToInt (.constNat 0)) (.constInt (N : Int)) (.constNat TILE_N)
            (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K) ]
      have hEB : ∀ s3 e2 e3 e4 e5 e6 e10 F,
          e2 = (s3.setReg "m" .real [TILE_N, TILE_K] m0V).setReg "z" .real [TILE_N, TILE_K] z0V →
          stepForRangeIntAux "start_n" 0 (N : Int) TILE_N (fgFwdNoninnerLoop1Body input_ptr N K TILE_N TILE_K) e2 = some e3 →
          stepStmt (.assign .real [TILE_K] "m_reduced" (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "m"))) e3 = some e4 →
          stepStmt (.assign .real [TILE_K] "z"
            (.reduceSum ⟨0, by simp⟩ false
              (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "z")
                (.exp (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "m")
                  (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "m_reduced"))))))) e4 = some e5 →
          e6 = e5.setReg "m" .real [TILE_K] mRedV →
          e5.regs .real [TILE_K] "m_reduced" = some mRedV →
          stepStmts (fgPrevMultipleStmts "__veritile_statement_jit_0" "__veritile_statement_jit_1" "__veritile_statement_jit_2" N TILE_N) e6 = some e10 →
          stepForRangeIntAux "start_n" 0 (N : Int) TILE_N (fgFwdNoninnerLoop2Body output_ptr input_ptr N K TILE_N TILE_K) e10 = some F →
          stepStmts eBranch s3 = some F := by
        intro s3 e2 e3 e4 e5 e6 e10 F he2 hl1 hmr hzr he6 hmr5 hpr hl2
        dsimp only [eBranch]
        rw [List.append_assoc]
        rw [stepStmts.append_some (s' := e6) (by
          rw [stepStmts.cons_some (s' := s3.setReg "m" .real [TILE_N, TILE_K] m0V) (by unfold stepStmt; unfold evalOp; simp [m0V])]
          rw [stepStmts.cons_some (s' := e2) (by rw [he2]; unfold stepStmt; unfold evalOp; simp [z0V])]
          rw [stepStmts.cons_some (s' := e3) (by
            rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (N : Int)) (stepV := TILE_N)
              (by simp [evalOp]) (by simp) (by simp)]; exact hl1)]
          rw [stepStmts.cons_some (s' := e4) hmr, stepStmts.cons_some (s' := e5) hzr]
          rw [stepStmts.cons_some (s' := e6) (by rw [he6]; simp [stepStmt, hmr5, Option.bind]), stepStmts.nil])]
        rw [stepStmts.append_some hpr]
        rw [stepStmts.cons_some (by
          rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (N : Int)) (stepV := TILE_N)
            (by simp [evalOp]) (by simp) (by simp)]; exact hl2), stepStmts.nil]
      have hEB1 := hEB s3₁ e2₁ e3₁ e4₁ e5₁ e6₁ e10₁ F₁ rfl (by simpa using hL1_1) hMR1 hZR1 rfl
        (by simp [e5₁, e4₁]) hPrev1 (by simpa using hL2_1)
      have hEB2 := hEB s3₂ e2₂ e3₂ e4₂ e5₂ e6₂ e10₂ F₂ rfl (by simpa using hL1_2) hMR2 hZR2 rfl
        (by simp [e5₂, e4₂]) hPrev2 (by simpa using hL2_2)
      have hStitch : ∀ bs s3 F, stepStmts (kn.body.take 3) bs = some s3 →
          stepStmts eBranch s3 = some F → exec kn bs = some F := by
        intro bs s3 F hp heb
        change stepStmts kn.body bs = some F
        rw [← List.take_append_drop 3 kn.body, stepStmts.append_some hp]
        obtain ⟨tb, hD⟩ : ∃ tb, kn.body.drop 3 = [.ifThenElse (.constBool false) tb eBranch] := ⟨_, rfl⟩
        rw [hD, stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp])]; exact heb), stepStmts.nil]
      refine ⟨F₁, F₂, hStitch st₁ s3₁ F₁ hP3_1 hEB1, hStitch st₂ s3₂ F₂ hP3_2 hEB2,
        fun r o hnot => by
          have h := hW1 r o hnot; simp only [e10₁, e6₁, e5₁, e4₁, BlockState.setReg] at h
          rw [hMem1] at h; simpa [e2₁, s3₁, mkInit3, BlockState.setReg] using h,
        fun r o hnot => by
          have h := hW2 r o hnot; simp only [e10₂, e6₂, e5₂, e4₂, BlockState.setReg] at h
          rw [hMem2] at h; simpa [e2₂, s3₂, mkInit3, BlockState.setReg] using h,
        agreeOn_mono hAgF fun r o ho => Or.inr ho⟩
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (softmax_flaggems_forward_noninner_foot_inBounds output_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA G_m G_k hGm)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, n1, l1, hn1, hl1, hk1, ho1⟩
    rcases h₂ with ⟨_, n2, l2, hn2, hl2, hk2, ho2⟩
    have hn1' : n1 < N := by cases ONE_TILE_PER_CTA; exact hn1; exact lt_of_lt_of_le hn1 (Nat.min_le_right _ _)
    have hn2' : n2 < N := by cases ONE_TILE_PER_CTA; exact hn2; exact lt_of_lt_of_le hn2 (Nat.min_le_right _ _)
    obtain ⟨hpm, hpk⟩ := fg_noninner_addr_injective hn1' hn2' hl1 hl2 hk1 hk2 (ho1.symm.trans ho2)
    exact hne (grid2_ext hpm hpk)

/-- Per-program write footprint of `softmax_flaggems` `forward_inner`. -/
def fgFwdInnerOwn (output_ptr : RegionName) (N TILE_N : Nat) (ONE_TILE_PER_CTA : Bool)
    (pid_m : Nat) : WriteFootprint :=
  fun (r, o) => r = output_ptr ∧ ∃ n,
    (if ONE_TILE_PER_CTA then n < min TILE_N N else n < N) ∧ o = pid_m * N + n

/-- Tight per-program read domain of `softmax_flaggems` `forward_inner`. -/
def fgFwdInnerRead (input_ptr : RegionName) (N TILE_N : Nat) (ONE_TILE_PER_CTA : Bool)
    (pid_m : Nat) : RegionName × Nat → Prop :=
  fun (r, o) => r = input_ptr ∧ ∃ n,
    (if ONE_TILE_PER_CTA then n < min TILE_N N else n < N) ∧ o = pid_m * N + n

private def fgFwdInnerLoop1Body (TILE_N : Nat) : List Stmt :=
  [ .assign .int [TILE_N] "n_offsets" (.add .int Broadcast.scalarL (.ref .int [] "start_n") (.castNatToInt (.arange TILE_N)))
  , .assign .real [TILE_N] "inp"
      (.load .real (.ptr (.ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets")))) .none)
  , .assign .real [TILE_N] "m_new" (.maximumFloat .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "inp"))
  , .assign .real [TILE_N] "z"
      (.add .real Broadcast.nil.consSame
        (.mul .real Broadcast.nil.consSame (.ref .real [TILE_N] "z")
          (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "m_new"))))
        (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "inp") (.ref .real [TILE_N] "m_new"))))
  , .assign .real [TILE_N] "m" (.ref .real [TILE_N] "m_new") ]

private def fgFwdInnerLoop2Body (N TILE_N : Nat) : List Stmt :=
  [ .assign .int [TILE_N] "n_offsets" (.add .int Broadcast.scalarL (.ref .int [] "start_n") (.castNatToInt (.arange TILE_N)))
  , .assign .bool [TILE_N] "mask" (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.constInt (N : Int)))
  , .assign .real [TILE_N] "inp"
      (.load .real (.ptr (.ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets"))))
        (.maskOther (.ref .bool [TILE_N] "mask") (.broadcast .negInf [TILE_N])))
  , .assign .real [TILE_N] "m_new" (.maximumFloat .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "inp"))
  , .assign .real [TILE_N] "z"
      (.add .real Broadcast.nil.consSame
        (.mul .real Broadcast.nil.consSame (.ref .real [TILE_N] "z")
          (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "m_new"))))
        (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "inp") (.ref .real [TILE_N] "m_new"))))
  , .assign .real [TILE_N] "m" (.ref .real [TILE_N] "m_new") ]

private def fgFwdInnerLoop3Body (N TILE_N : Nat) : List Stmt :=
  [ .assign .int [TILE_N] "n_offsets"
      (.add .int Broadcast.scalarL (.sub .int Broadcast.nil (.ref .int [] "previous_multiple") (.castNatToInt (.ref .nat [] "start_n")))
        (.castNatToInt (.arange TILE_N)))
  , .assign .bool [TILE_N] "mask" (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.constInt (N : Int)))
  , .assign .real [TILE_N] "inp"
      (.load .real (.ptr (.ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets"))))
        (.maskOther (.ref .bool [TILE_N] "mask") (.broadcast .negInf [TILE_N])))
  , .assign .real [TILE_N] "o"
      (.div .real Broadcast.scalarR
        (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "inp") (.ref .real [] "m")))
        (.ref .real [] "z"))
  , .store .real [TILE_N]
      (.ptr (.ptrAdd Broadcast.scalarL (.ref .ptr [] "output_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets"))))
      (.ref .real [TILE_N] "o") (.mask (.ref .bool [TILE_N] "mask")) ]

private def fgFwdInnerLoop4Body (TILE_N : Nat) : List Stmt :=
  [ .assign .int [TILE_N] "n_offsets"
      (.add .int Broadcast.scalarL (.sub .int Broadcast.nil (.ref .int [] "previous_multiple") (.ref .int [] "start_n"))
        (.castNatToInt (.arange TILE_N)))
  , .assign .real [TILE_N] "inp"
      (.load .real (.ptr (.ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets")))) .none)
  , .assign .real [TILE_N] "o"
      (.div .real Broadcast.scalarR
        (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "inp") (.ref .real [] "m")))
        (.ref .real [] "z"))
  , .store .real [TILE_N]
      (.ptr (.ptrAdd Broadcast.scalarL (.ref .ptr [] "output_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets"))))
      (.ref .real [TILE_N] "o") .none ]

private theorem fg_fwd_inner_loop1_lockstep (input_ptr output_ptr : RegionName)
    (N TILE_N pid_m : Nat) (hTN : 0 < TILE_N) (hN : 0 < N) :
    let q : Nat := (N + TILE_N - 1) / TILE_N
    let pm : Nat := (q - 1) * TILE_N
    ∀ (rem step : Nat), rem = (q - 1) - step → step ≤ q - 1 →
      ∀ (s₁ s₂ : BlockState) (mV zV : Tile .real [TILE_N]),
        s₁.AgreeOn (fun r o => fgFwdInnerRead input_ptr N TILE_N false pid_m (r, o)) s₂ →
        s₁.regs .ptr [] "input_ptr" = some (Tile.scalar (input_ptr, pid_m * N)) →
        s₁.regs .ptr [] "output_ptr" = some (Tile.scalar (output_ptr, pid_m * N)) →
        s₁.regs .int [] "previous_multiple" = some (Tile.scalar (pm : Int)) →
        s₁.regs .real [TILE_N] "m" = some mV →
        s₁.regs .real [TILE_N] "z" = some zV →
        ∃ F₁ F₂ mV' zV',
          stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (pm : Int) TILE_N
            (fgFwdInnerLoop1Body TILE_N) s₁ = some F₁ ∧
          stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (pm : Int) TILE_N
            (fgFwdInnerLoop1Body TILE_N) s₂ = some F₂ ∧
          F₁.mem = s₁.mem ∧ F₂.mem = s₂.mem ∧
          F₁.regs .ptr [] "input_ptr" = some (Tile.scalar (input_ptr, pid_m * N)) ∧
          F₁.regs .ptr [] "output_ptr" = some (Tile.scalar (output_ptr, pid_m * N)) ∧
          F₁.regs .int [] "previous_multiple" = some (Tile.scalar (pm : Int)) ∧
          F₁.regs .real [TILE_N] "m" = some mV' ∧
          F₁.regs .real [TILE_N] "z" = some zV' ∧
          F₁.AgreeOn (fun r o => fgFwdInnerRead input_ptr N TILE_N false pid_m (r, o)) F₂ := by
  intro q pm rem
  have hqPos : 1 ≤ q := by
    dsimp only [q]; exact Nat.div_pos (by omega) hTN
  have hPmLtN : pm < N := by
    dsimp only [pm, q]
    have h1 : ((N + TILE_N - 1) / TILE_N) * TILE_N ≤ N + TILE_N - 1 := by
      rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
    have h2 : ((N + TILE_N - 1) / TILE_N - 1 + 1) * TILE_N = ((N + TILE_N - 1) / TILE_N) * TILE_N := by
      congr 1; omega
    simp only [Nat.add_mul, Nat.one_mul] at h2; omega
  induction rem with
  | zero =>
    intro step hrem hle s₁ s₂ mV zV hAg hIn hOut hPm hM hZ
    have hGe : (pm : Int) ≤ ((step * TILE_N : Nat) : Int) := by
      have : step = q - 1 := by omega
      subst this; exact le_refl _
    exact ⟨s₁, s₂, mV, zV, stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe,
      stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe, rfl, rfl, hIn, hOut, hPm, hM, hZ, hAg⟩
  | succ rem ih =>
    intro step hrem hle s₁ s₂ mV zV hAg hIn hOut hPm hM hZ
    have hStepLt : step * TILE_N < pm := by
      have h1 : step + 1 ≤ q - 1 := by omega
      have h2 : (step + 1) * TILE_N ≤ (q - 1) * TILE_N := Nat.mul_le_mul_right TILE_N h1
      simp only [Nat.add_mul, Nat.one_mul] at h2; dsimp only [pm]; omega
    let u0₁ := s₁.setReg "start_n" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    let u0₂ := s₂.setReg "start_n" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg _ _ _ _
    let nOffV : Tile .int [TILE_N] := ⟨fun j => ((step * TILE_N + j.1.val : Nat) : Int)⟩
    let u1₁ := u0₁.setReg "n_offsets" .int [TILE_N] nOffV
    let u1₂ := u0₂.setReg "n_offsets" .int [TILE_N] nOffV
    have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg _ _ _ nOffV
    let ptrV : Tile .ptr [TILE_N] := ⟨fun j => (input_ptr, pid_m * N + (step * TILE_N + j.1.val))⟩
    have hPtrEval : ∀ bs : BlockState,
        bs.regs .ptr [] "input_ptr" = some (Tile.scalar (input_ptr, pid_m * N)) →
        bs.regs .int [TILE_N] "n_offsets" = some nOffV →
        evalOp (.ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets"))) bs = some ptrV := by
      intro bs hi hn; unfold evalOp; simp only [evalOp, hi, hn, Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro j; simp only [ptrV, nOffV, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Int.toNat_natCast]
    obtain ⟨inpV, hInp1, hInp2⟩ := evalOp_load_ptr_none_agree (dt := .real) (sh := [TILE_N])
      (ptr := .ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets")))
      (pad := .zero) (pv := ptrV)
      (hPtrEval u1₁ (by simp [u1₁, u0₁, BlockState.setReg, hIn]) (by simp [u1₁, BlockState.setReg]))
      (hPtrEval u1₂ (by rw [← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, hIn]) (by simp [u1₂, BlockState.setReg]))
      (fun j => by
        have hlt : step * TILE_N + j.1.val < N := by
          have h1 : step + 1 ≤ q - 1 := by omega
          have h2 : (step + 1) * TILE_N ≤ pm := Nat.mul_le_mul_right TILE_N h1
          simp only [Nat.add_mul, Nat.one_mul] at h2; omega
        exact hAg1.mem ⟨rfl, step * TILE_N + j.1.val, hlt, rfl⟩)
    let u2₁ := u1₁.setReg "inp" .real [TILE_N] inpV; let u2₂ := u1₂.setReg "inp" .real [TILE_N] inpV
    have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg _ _ _ inpV
    obtain ⟨mNewV, hMN1, hMN2, hAg3⟩ := stepStmt_assign_opaque_agree (d := .real) "m_new"
      (.maximumFloat .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "inp")) hAg2
      (evalOp_ex_maximumFloat (d := .real) ⟨mV, by simp [u2₁, u1₁, u0₁, BlockState.setReg, hM]⟩ ⟨inpV, by simp [u2₁, BlockState.setReg]⟩)
    let u3₁ := u2₁.setReg "m_new" .real [TILE_N] mNewV; let u3₂ := u2₂.setReg "m_new" .real [TILE_N] mNewV
    have hAg3' : u3₁.AgreeOn _ u3₂ := hAg3
    obtain ⟨zV1, hZ1, hZ2, hAg4⟩ := stepStmt_assign_opaque_agree (d := .real) "z"
      (.add .real Broadcast.nil.consSame
        (.mul .real Broadcast.nil.consSame (.ref .real [TILE_N] "z")
          (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "m_new"))))
        (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "inp") (.ref .real [TILE_N] "m_new")))) hAg3'
      (evalOp_ex_add
        (evalOp_ex_mul ⟨zV, by simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hZ]⟩
          (evalOp_ex_exp (evalOp_ex_sub ⟨mV, by simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hM]⟩ ⟨mNewV, by simp [u3₁, BlockState.setReg]⟩)))
        (evalOp_ex_exp (evalOp_ex_sub ⟨inpV, by simp [u3₁, u2₁, BlockState.setReg]⟩ ⟨mNewV, by simp [u3₁, BlockState.setReg]⟩)))
    let u4₁ := u3₁.setReg "z" .real [TILE_N] zV1; let u4₂ := u3₂.setReg "z" .real [TILE_N] zV1
    have hAg4' : u4₁.AgreeOn _ u4₂ := hAg4
    let u5₁ := u4₁.setReg "m" .real [TILE_N] mNewV; let u5₂ := u4₂.setReg "m" .real [TILE_N] mNewV
    have hAg5 : u5₁.AgreeOn _ u5₂ := hAg4'.setReg _ _ _ mNewV
    have hNOffStep : ∀ bs : BlockState, bs.regs .int [] "start_n" = some (Tile.scalar ((step * TILE_N : Nat) : Int)) →
        stepStmt (.assign .int [TILE_N] "n_offsets" (.add .int Broadcast.scalarL (.ref .int [] "start_n") (.castNatToInt (.arange TILE_N)))) bs =
          some (bs.setReg "n_offsets" .int [TILE_N] nOffV) := by
      intro bs hs; unfold stepStmt; simp only [evalOp, hs, Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "n_offsets" .int [TILE_N]); apply tile_ext; intro j
      simp only [nOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec, NumericDType.add, Int.ofNat_eq_natCast, ← Int.natCast_add]
    have hBody1 : stepStmts (fgFwdInnerLoop1Body TILE_N) u0₁ = some u5₁ := by
      dsimp only [fgFwdInnerLoop1Body]
      rw [stepStmts.cons_some (s' := u1₁) (hNOffStep u0₁ (by simp [u0₁, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := u2₁) (by unfold stepStmt; rw [hInp1]; rfl)]
      rw [stepStmts.cons_some (s' := u3₁) hMN1, stepStmts.cons_some (s' := u4₁) hZ1]
      rw [stepStmts.cons_some (s' := u5₁) (by simp [stepStmt, u5₁, u4₁, u3₁, BlockState.setReg]), stepStmts.nil]
    have hBody2 : stepStmts (fgFwdInnerLoop1Body TILE_N) u0₂ = some u5₂ := by
      dsimp only [fgFwdInnerLoop1Body]
      rw [stepStmts.cons_some (s' := u1₂) (hNOffStep u0₂ (by simp [u0₂, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := u2₂) (by unfold stepStmt; rw [hInp2]; rfl)]
      rw [stepStmts.cons_some (s' := u3₂) hMN2, stepStmts.cons_some (s' := u4₂) hZ2]
      rw [stepStmts.cons_some (s' := u5₂) (by simp [stepStmt, u5₂, u4₂, u3₂, BlockState.setReg]), stepStmts.nil]
    obtain ⟨F₁, F₂, mV', zV', hRec1, hRec2, hMem1, hMem2, hInF, hOutF, hPmF, hMF, hZF, hAgF⟩ :=
      ih (step + 1) (by omega) (by omega) u5₁ u5₂ mNewV zV1 hAg5
        (by simp [u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hIn])
        (by simp [u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hOut])
        (by simp [u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPm])
        (by simp [u5₁, BlockState.setReg]) (by simp [u5₁, u4₁, BlockState.setReg])
    have hStepAdd : (((step * TILE_N : Nat) : Int) + (TILE_N : Int)) = (((step + 1) * TILE_N : Nat) : Int) := by
      simp only [Nat.add_mul, Nat.one_mul, Int.natCast_add]
    have hS1 : stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (pm : Int) TILE_N
        (fgFwdInnerLoop1Body TILE_N) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₁] at hBody1; rw [hBody1, hStepAdd]; exact hRec1
    have hS2 : stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (pm : Int) TILE_N
        (fgFwdInnerLoop1Body TILE_N) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₂] at hBody2; rw [hBody2, hStepAdd]; exact hRec2
    exact ⟨F₁, F₂, mV', zV', hS1, hS2, hMem1, hMem2, hInF, hOutF, hPmF, hMF, hZF, hAgF⟩

private theorem fg_fwd_inner_loop4_lockstep (output_ptr input_ptr : RegionName)
    (N TILE_N pid_m : Nat) (hTN : 0 < TILE_N) (hN : 0 < N)
    (mV zV : Tile .real []) :
    let q : Nat := (N + TILE_N - 1) / TILE_N
    let pm : Nat := (q - 1) * TILE_N
    ∀ (rem step : Nat), rem = q - step → 1 ≤ step → step ≤ q →
      ∀ (s₁ s₂ : BlockState),
        s₁.AgreeOn (fun r o => fgFwdInnerRead input_ptr N TILE_N false pid_m (r, o) ∨
          (r = output_ptr ∧ ∃ n, rem * TILE_N ≤ n ∧ n < N ∧ o = pid_m * N + n)) s₂ →
        s₁.regs .ptr [] "input_ptr" = some (Tile.scalar (input_ptr, pid_m * N)) →
        s₁.regs .ptr [] "output_ptr" = some (Tile.scalar (output_ptr, pid_m * N)) →
        s₁.regs .int [] "previous_multiple" = some (Tile.scalar (pm : Int)) →
        s₁.regs .real [] "m" = some mV →
        s₁.regs .real [] "z" = some zV →
        ∃ F₁ F₂,
          stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgFwdInnerLoop4Body TILE_N) s₁ = some F₁ ∧
          stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgFwdInnerLoop4Body TILE_N) s₂ = some F₂ ∧
          BlockState.WriteWithin (fgFwdInnerOwn output_ptr N TILE_N false pid_m) s₁ F₁ ∧
          BlockState.WriteWithin (fgFwdInnerOwn output_ptr N TILE_N false pid_m) s₂ F₂ ∧
          F₁.AgreeOn (fun r o => fgFwdInnerRead input_ptr N TILE_N false pid_m (r, o) ∨
            fgFwdInnerOwn output_ptr N TILE_N false pid_m (r, o)) F₂ := by
  intro q pm rem
  have hqPos : 1 ≤ q := by dsimp only [q]; exact Nat.div_pos (by omega) hTN
  have hPmLtN : pm < N := by
    dsimp only [pm, q]
    have h1 : ((N + TILE_N - 1) / TILE_N) * TILE_N ≤ N + TILE_N - 1 := by
      rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
    have h2 : ((N + TILE_N - 1) / TILE_N - 1 + 1) * TILE_N = ((N + TILE_N - 1) / TILE_N) * TILE_N := by
      congr 1; omega
    simp only [Nat.add_mul, Nat.one_mul] at h2; omega
  induction rem with
  | zero =>
    intro step hrem _ hle s₁ s₂ hAg _ _ _ _ _
    have hGe : (N : Int) ≤ ((step * TILE_N : Nat) : Int) := by
      have h1 : N ≤ q * TILE_N := nat_le_cdiv_mul' N TILE_N hTN
      have h2 : q * TILE_N ≤ step * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      omega
    refine ⟨s₁, s₂, stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe,
      stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe, fun _ _ _ => rfl, fun _ _ _ => rfl,
      agreeOn_mono hAg fun r o ho => ?_⟩
    rcases ho with hRd | ⟨hr, n, hn, ho⟩
    · exact Or.inl hRd
    · exact Or.inr ⟨hr, n, by simp, hn, ho⟩
  | succ rem ih =>
    intro step hrem hStep1 hle s₁ s₂ hAg hIn hOut hPrev hM hZ
    have hStepLt : step * TILE_N < N := by
      have hmul : (step + 1) * TILE_N ≤ q * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      have hdm : q * TILE_N ≤ N + TILE_N - 1 := by
        dsimp only [q]; rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
      simp only [Nat.add_mul, Nat.one_mul] at hmul; omega
    have hSubPm : (pm : Int) - ((step * TILE_N : Nat) : Int) = ((rem * TILE_N : Nat) : Int) := by
      dsimp only [pm]
      have h1 : q - 1 = rem + step := by omega
      rw [h1]; push_cast; ring
    have hRemBound : ∀ l < TILE_N, rem * TILE_N + l < N := by
      intro l hl
      have h1 : rem + 1 ≤ q - 1 := by omega
      have h2 : (rem + 1) * TILE_N ≤ pm := Nat.mul_le_mul_right TILE_N h1
      simp only [Nat.add_mul, Nat.one_mul] at h2; omega
    let u0₁ := s₁.setReg "start_n" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    let u0₂ := s₂.setReg "start_n" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg _ _ _ _
    let nOffV : Tile .int [TILE_N] := ⟨fun j => ((rem * TILE_N + j.1.val : Nat) : Int)⟩
    let u1₁ := u0₁.setReg "n_offsets" .int [TILE_N] nOffV
    let u1₂ := u0₂.setReg "n_offsets" .int [TILE_N] nOffV
    have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg _ _ _ nOffV
    let inPtrV : Tile .ptr [TILE_N] := ⟨fun j => (input_ptr, pid_m * N + (rem * TILE_N + j.1.val))⟩
    let outPtrV : Tile .ptr [TILE_N] := ⟨fun j => (output_ptr, pid_m * N + (rem * TILE_N + j.1.val))⟩
    have hPtrEval : ∀ (bs : BlockState) (rn : RegName) (reg : RegionName),
        bs.regs .ptr [] rn = some (Tile.scalar (reg, pid_m * N)) →
        bs.regs .int [TILE_N] "n_offsets" = some nOffV →
        evalOp (.ptrAdd Broadcast.scalarL (.ref .ptr [] rn) (.castIntToNat (.ref .int [TILE_N] "n_offsets"))) bs =
          some ⟨fun j => (reg, pid_m * N + (rem * TILE_N + j.1.val))⟩ := by
      intro bs rn reg hr hn; unfold evalOp; simp only [evalOp, hr, hn, Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro j; simp only [nOffV, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Int.toNat_natCast]
    obtain ⟨inpV, hInp1, hInp2⟩ := evalOp_load_ptr_none_agree (dt := .real) (sh := [TILE_N])
      (ptr := .ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets")))
      (pad := .zero) (pv := inPtrV)
      (hPtrEval u1₁ "input_ptr" input_ptr (by simp [u1₁, u0₁, BlockState.setReg, hIn]) (by simp [u1₁, BlockState.setReg]))
      (hPtrEval u1₂ "input_ptr" input_ptr (by rw [← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, hIn]) (by simp [u1₂, BlockState.setReg]))
      (fun j => hAg1.mem (Or.inl ⟨rfl, rem * TILE_N + j.1.val, hRemBound j.1.val j.1.isLt, rfl⟩))
    let u2₁ := u1₁.setReg "inp" .real [TILE_N] inpV; let u2₂ := u1₂.setReg "inp" .real [TILE_N] inpV
    have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg _ _ _ inpV
    obtain ⟨oV, hO1, hO2, hAg3⟩ := stepStmt_assign_opaque_agree (d := .real) "o"
      (.div .real Broadcast.scalarR
        (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "inp") (.ref .real [] "m")))
        (.ref .real [] "z")) hAg2
      (evalOp_ex_div
        (evalOp_ex_exp (evalOp_ex_sub ⟨inpV, by simp [u2₁, BlockState.setReg]⟩ ⟨mV, by simp [u2₁, u1₁, u0₁, BlockState.setReg, hM]⟩))
        ⟨zV, by simp [u2₁, u1₁, u0₁, BlockState.setReg, hZ]⟩)
    let u3₁ := u2₁.setReg "o" .real [TILE_N] oV; let u3₂ := u2₂.setReg "o" .real [TILE_N] oV
    have hAg3' : u3₁.AgreeOn _ u3₂ := hAg3
    obtain ⟨u4₁, u4₂, hSt1, hSt2, hW1, hW2, hR4, hAg4⟩ := stepStmt_store_ptr_none_agree
      (dt := .real) (sh := [TILE_N])
      (ptr := .ptrAdd Broadcast.scalarL (.ref .ptr [] "output_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets")))
      (val := .ref .real [TILE_N] "o") (pv := outPtrV) (vv := oV)
      (own := fgFwdInnerOwn output_ptr N TILE_N false pid_m) hAg3'
      (by simp [u3₁, BlockState.setReg]) (by simp [u3₂, BlockState.setReg])
      (hPtrEval u3₁ "output_ptr" output_ptr (by simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hOut]) (by simp [u3₁, u2₁, u1₁, BlockState.setReg]))
      (hPtrEval u3₂ "output_ptr" output_ptr (by rw [← hAg3'.regs]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hOut]) (by simp [u3₂, u2₂, u1₂, BlockState.setReg]))
      (fun j => ⟨rfl, rem * TILE_N + j.1.val, hRemBound j.1.val j.1.isLt, rfl⟩)
    have hNOffStep : ∀ bs : BlockState,
        bs.regs .int [] "previous_multiple" = some (Tile.scalar (pm : Int)) →
        bs.regs .int [] "start_n" = some (Tile.scalar ((step * TILE_N : Nat) : Int)) →
        stepStmt (.assign .int [TILE_N] "n_offsets"
          (.add .int Broadcast.scalarL (.sub .int Broadcast.nil (.ref .int [] "previous_multiple") (.ref .int [] "start_n"))
            (.castNatToInt (.arange TILE_N)))) bs = some (bs.setReg "n_offsets" .int [TILE_N] nOffV) := by
      intro bs hpr hst; unfold stepStmt; simp only [evalOp, hpr, hst, Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "n_offsets" .int [TILE_N]); apply tile_ext; intro j
      simp only [nOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
        NumericDType.add, NumericDType.sub, Int.ofNat_eq_natCast, hSubPm, ← Int.natCast_add]
    have hBody1 : stepStmts (fgFwdInnerLoop4Body TILE_N) u0₁ = some u4₁ := by
      dsimp only [fgFwdInnerLoop4Body]
      rw [stepStmts.cons_some (s' := u1₁) (hNOffStep u0₁ (by simp [u0₁, BlockState.setReg, hPrev]) (by simp [u0₁, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := u2₁) (by unfold stepStmt; rw [hInp1]; rfl)]
      rw [stepStmts.cons_some (s' := u3₁) hO1, stepStmts.cons_some (s' := u4₁) hSt1, stepStmts.nil]
    have hBody2 : stepStmts (fgFwdInnerLoop4Body TILE_N) u0₂ = some u4₂ := by
      dsimp only [fgFwdInnerLoop4Body]
      rw [stepStmts.cons_some (s' := u1₂) (hNOffStep u0₂ (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hPrev]) (by simp [u0₂, BlockState.setReg]))]
      rw [stepStmts.cons_some (s' := u2₂) (by unfold stepStmt; rw [hInp2]; rfl)]
      rw [stepStmts.cons_some (s' := u3₂) hO2, stepStmts.cons_some (s' := u4₂) hSt2, stepStmts.nil]
    have hAg4' : u4₁.AgreeOn (fun r o => fgFwdInnerRead input_ptr N TILE_N false pid_m (r, o) ∨
        (r = output_ptr ∧ ∃ n, rem * TILE_N ≤ n ∧ n < N ∧ o = pid_m * N + n)) u4₂ :=
      agreeOn_mono hAg4 fun r o ho => by
        rcases ho with hRd | ⟨hr, n, hnLo, hnN, ho⟩
        · exact Or.inl (Or.inl hRd)
        · by_cases hGe : (rem + 1) * TILE_N ≤ n
          · exact Or.inl (Or.inr ⟨hr, n, hGe, hnN, ho⟩)
          · have hlt : n - rem * TILE_N < TILE_N := by simp only [Nat.add_mul, Nat.one_mul] at hGe; omega
            have hEqN : rem * TILE_N + (n - rem * TILE_N) = n := by omega
            refine Or.inr ⟨⟨⟨n - rem * TILE_N, hlt⟩, PUnit.unit⟩, Prod.ext hr.symm ?_⟩
            simp [outPtrV, hEqN, ho]
    obtain ⟨F₁, F₂, hRec1, hRec2, hRW1, hRW2, hAgF⟩ :=
      ih (step + 1) (by omega) (by omega) (by omega) u4₁ u4₂ hAg4'
        (by rw [hR4]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hIn])
        (by rw [hR4]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hOut])
        (by rw [hR4]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hPrev])
        (by rw [hR4]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hM])
        (by rw [hR4]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hZ])
    have hStepAdd : (((step * TILE_N : Nat) : Int) + (TILE_N : Int)) = (((step + 1) * TILE_N : Nat) : Int) := by
      simp only [Nat.add_mul, Nat.one_mul, Int.natCast_add]
    have hS1 : stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgFwdInnerLoop4Body TILE_N) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₁] at hBody1; rw [hBody1, hStepAdd]; exact hRec1
    have hS2 : stepForRangeIntAux "start_n" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgFwdInnerLoop4Body TILE_N) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₂] at hBody2; rw [hBody2, hStepAdd]; exact hRec2
    refine ⟨F₁, F₂, hS1, hS2,
      fun r o hnot => (hW1 r o hnot).trans (hRW1 r o hnot),
      fun r o hnot => (hW2 r o hnot).trans (hRW2 r o hnot), hAgF⟩

/-- Row 7 (`softmax_flaggems` forward inner): every written cell lies in `output_ptr` within `[0, M * N)`. -/
theorem softmax_flaggems_forward_inner_foot_inBounds
    (output_ptr : RegionName) (M N TILE_N : Nat) (ONE_TILE_PER_CTA : Bool) (G_m : Nat)
    (hGm : G_m ≤ M) (idx : GridIndex ⟨[G_m]⟩) (r : RegionName) (o : Nat)
    (ha : fgFwdInnerOwn output_ptr N TILE_N ONE_TILE_PER_CTA (idx.toPids 0) (r, o)) :
    o < regionAlloc output_ptr (M * N) r := by
  rcases ha with ⟨rfl, n, hn, rfl⟩
  have hn' : n < N := by cases ONE_TILE_PER_CTA; exact hn; exact lt_of_lt_of_le hn (Nat.min_le_right _ _)
  have hmLt : idx.toPids 0 < M := lt_of_lt_of_le (grid1_pid0_lt idx) hGm
  have hmS : (idx.toPids 0 + 1) * N ≤ M * N := Nat.mul_le_mul_right N hmLt
  rw [Nat.add_mul, Nat.one_mul] at hmS
  simp only [regionAlloc, ↓reduceIte]; omega

/-- Full structural `GridStructural` theorem for `softmax_flaggems` `forward_inner`
(both `ONE_TILE_PER_CTA = true` and `false`). -/
theorem softmax_flaggems_forward_inner_structural
    (output_ptr input_ptr : RegionName) (M N TILE_N : Nat) (ONE_TILE_PER_CTA : Bool)
    (G_m : Nat) (hTN : 0 < TILE_N) (hN : ONE_TILE_PER_CTA = false → 0 < N) (hGm : G_m ≤ M) (s : BlockState) :
    GridStructural (forward_inner output_ptr input_ptr M N TILE_N ONE_TILE_PER_CTA).toAlgKernel
      ⟨[G_m]⟩
      (fun idx => fgFwdInnerOwn output_ptr N TILE_N ONE_TILE_PER_CTA (idx.toPids 0))
      (fun idx => fgFwdInnerRead input_ptr N TILE_N ONE_TILE_PER_CTA (idx.toPids 0))
      (regionAlloc output_ptr (M * N)) s := by
  let kn := (forward_inner output_ptr input_ptr M N TILE_N ONE_TILE_PER_CTA).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G_m]⟩),
      ProgramStructural kn
        (fgFwdInnerOwn output_ptr N TILE_N ONE_TILE_PER_CTA (idx.toPids 0))
        (fgFwdInnerRead input_ptr N TILE_N ONE_TILE_PER_CTA (idx.toPids 0))
        (st.withGridIndex idx) := by
    intro st idx
    apply ProgramStructural.ofLockstep
    intro st₁ st₂ hAg hpids _ _ _
    let pid_m := idx.toPids 0
    have hp0 : st₁.pids 0 = pid_m := by rw [hpids]; rfl
    let s1₁ := st₁.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))
    let s1₂ := st₂.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))
    have hAg1 : s1₁.AgreeOn _ s1₂ := hAg.setReg _ _ _ _
    rcases (by cases ONE_TILE_PER_CTA <;> simp : ONE_TILE_PER_CTA = true ∨ ONE_TILE_PER_CTA = false) with rfl | rfl
    ·
      let nOffV : Tile .int [TILE_N] := ⟨fun j => (j.1.val : Int)⟩
      let offV : Tile .int [TILE_N] := ⟨fun j => ((pid_m * N + j.1.val : Nat) : Int)⟩
      let inPtrV : Tile .ptr [TILE_N] := ⟨fun j => (input_ptr, pid_m * N + j.1.val)⟩
      let outPtrV : Tile .ptr [TILE_N] := ⟨fun j => (output_ptr, pid_m * N + j.1.val)⟩
      let maskV : Tile .bool [TILE_N] := ⟨fun j => decide (j.1.val < N)⟩
      let tBranch : List Stmt :=
        [ .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
        , .assign .int [TILE_N] "offset"
            (.add .int Broadcast.scalarL (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int)))
              (.ref .int [TILE_N] "n_offsets"))
        , .assign .ptr [TILE_N] "input_ptrs"
            (.ptrAdd Broadcast.scalarL (.ptrBase input_ptr) (.castIntToNat (.ref .int [TILE_N] "offset")))
        , .assign .bool [TILE_N] "mask"
            (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.constInt (N : Int)))
        , .assign .real [TILE_N] "__veritile_load_0"
            (.load .real (.ptr (.ref .ptr [TILE_N] "input_ptrs"))
              (.maskOther (.ref .bool [TILE_N] "mask") (.broadcast .negInf [TILE_N])))
        , .assign .real [TILE_N] "inp" (.castFloat .real .real (.ref .real [TILE_N] "__veritile_load_0"))
        , .assign .real [] "m" (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N] "inp"))
        , .assign .real [TILE_N] "e" (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "inp") (.ref .real [] "m")))
        , .assign .real [] "z" (.reduceSum ⟨0, by simp⟩ false (.ref .real [TILE_N] "e"))
        , .assign .real [TILE_N] "out" (.div .real Broadcast.scalarR (.ref .real [TILE_N] "e") (.ref .real [] "z"))
        , .assign .ptr [TILE_N] "output_ptrs"
            (.ptrAdd Broadcast.scalarL (.ptrBase output_ptr) (.castIntToNat (.ref .int [TILE_N] "offset")))
        , .store .real [TILE_N] (.ptr (.ref .ptr [TILE_N] "output_ptrs")) (.ref .real [TILE_N] "out")
            (.mask (.ref .bool [TILE_N] "mask")) ]
      let mkT4 (bs : BlockState) : BlockState :=
        (((bs.setReg "n_offsets" .int [TILE_N] nOffV).setReg "offset" .int [TILE_N] offV).setReg
          "input_ptrs" .ptr [TILE_N] inPtrV).setReg "mask" .bool [TILE_N] maskV
      have hT4 : ∀ bs : BlockState, bs.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          stepStmts (tBranch.take 4) bs = some (mkT4 bs) := by
        intro bs hpm; dsimp only [tBranch, List.take, mkT4]
        let p1 := bs.setReg "n_offsets" .int [TILE_N] nOffV
        let p2 := p1.setReg "offset" .int [TILE_N] offV
        let p3 := p2.setReg "input_ptrs" .ptr [TILE_N] inPtrV
        let p4 := p3.setReg "mask" .bool [TILE_N] maskV
        rw [stepStmts.cons_some (s' := p1) (by unfold stepStmt; simp [evalOp, p1, nOffV])]
        rw [stepStmts.cons_some (s' := p2) (by
          have hpm1 : p1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by simp [p1, BlockState.setReg, hpm]
          have hno1 : p1.regs .int [TILE_N] "n_offsets" = some nOffV := by simp [p1, BlockState.setReg]
          unfold stepStmt; simp only [evalOp, hpm1, hno1, Bind.bind, Option.bind, Option.some.injEq]
          apply congrArg (p1.setReg "offset" .int [TILE_N]); apply tile_ext; intro j
          simp only [offV, nOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, NumericDType.add, NumericDType.mul, ← Int.natCast_mul, ← Int.natCast_add])]
        rw [stepStmts.cons_some (s' := p3) (by
          have ho2 : p2.regs .int [TILE_N] "offset" = some offV := by simp [p2, BlockState.setReg]
          unfold stepStmt; simp only [evalOp, ho2, Bind.bind, Option.bind, Option.some.injEq]
          apply congrArg (p2.setReg "input_ptrs" .ptr [TILE_N]); apply tile_ext; intro j
          simp only [inPtrV, offV, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Region.cast, Nat.zero_add, Int.toNat_natCast])]
        rw [stepStmts.cons_some (s' := p4) (by
          have hno3 : p3.regs .int [TILE_N] "n_offsets" = some nOffV := by simp [p3, p2, p1, BlockState.setReg]
          unfold stepStmt; simp only [evalOp, hno3, Bind.bind, Option.bind, Option.some.injEq]
          apply congrArg (p3.setReg "mask" .bool [TILE_N]); apply tile_ext; intro j
          simp only [maskV, nOffV, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, ComparableDType.lt, decide_eq_decide]
          change ((j.1.val : Int) < (N : Int)) ↔ (j.1.val < N); omega)]
        exact stepStmts.nil
      let t4₁ := mkT4 s1₁; let t4₂ := mkT4 s1₂
      have hT4_1 := hT4 s1₁ (by simp [s1₁, BlockState.setReg])
      have hT4_2 := hT4 s1₂ (by simp [s1₂, BlockState.setReg])
      have hAgT4 : t4₁.AgreeOn _ t4₂ := (((hAg1.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      have hNegInf : ∀ bs : BlockState, evalOp (.broadcast .negInf [TILE_N]) bs = some ⟨fun _ => none⟩ := fun _ => by
        unfold evalOp; unfold evalOp; rfl
      obtain ⟨ldV, hLd1, hLd2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [TILE_N])
        (ptr := .ref .ptr [TILE_N] "input_ptrs") (m := .ref .bool [TILE_N] "mask")
        (oth := .broadcast .negInf [TILE_N]) (pad := .zero) (pv := inPtrV) (mv := maskV) (ov := ⟨fun _ => none⟩)
        (by simp [t4₁, mkT4, BlockState.setReg]) (by simp [t4₂, mkT4, BlockState.setReg])
        (by simp [t4₁, mkT4, BlockState.setReg]) (by simp [t4₂, mkT4, BlockState.setReg])
        (hNegInf t4₁) (hNegInf t4₂)
        (fun j ha => by
          have hn : j.1.val < N := by simpa [maskV, decide_eq_true_eq] using ha
          exact hAgT4.mem ⟨rfl, j.1.val, lt_min j.1.isLt hn, rfl⟩)
      let t5₁ := t4₁.setReg "__veritile_load_0" .real [TILE_N] ldV
      let t5₂ := t4₂.setReg "__veritile_load_0" .real [TILE_N] ldV
      have hAgT5 : t5₁.AgreeOn _ t5₂ := hAgT4.setReg _ _ _ ldV
      obtain ⟨inpV, hInp1, hInp2, hAgT6⟩ := stepStmt_assign_opaque_agree (d := .real) "inp"
        (.castFloat .real .real (.ref .real [TILE_N] "__veritile_load_0")) hAgT5
        (evalOp_ex_castFloat (src := .real) (dst := .real) ⟨ldV, by simp [t5₁, BlockState.setReg]⟩)
      let t6₁ := t5₁.setReg "inp" .real [TILE_N] inpV; let t6₂ := t5₂.setReg "inp" .real [TILE_N] inpV
      have hAgT6' : t6₁.AgreeOn _ t6₂ := hAgT6
      obtain ⟨mV, hM1, hM2, hAgT7⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := []) "m"
        (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N] "inp")) hAgT6'
        (evalOp_ex_reduceMax ⟨0, by simp⟩ false (by simpa [TileShape.axisDim] using hTN) ⟨inpV, by simp [t6₁, BlockState.setReg]⟩)
      let t7₁ := t6₁.setReg "m" .real [] mV; let t7₂ := t6₂.setReg "m" .real [] mV
      have hAgT7' : t7₁.AgreeOn _ t7₂ := hAgT7
      obtain ⟨eV, hE1, hE2, hAgT8⟩ := stepStmt_assign_opaque_agree (d := .real) "e"
        (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "inp") (.ref .real [] "m"))) hAgT7'
        (evalOp_ex_exp (evalOp_ex_sub ⟨inpV, by simp [t7₁, t6₁, BlockState.setReg]⟩ ⟨mV, by simp [t7₁, BlockState.setReg]⟩))
      let t8₁ := t7₁.setReg "e" .real [TILE_N] eV; let t8₂ := t7₂.setReg "e" .real [TILE_N] eV
      have hAgT8' : t8₁.AgreeOn _ t8₂ := hAgT8
      obtain ⟨zV, hZ1, hZ2, hAgT9⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := []) "z"
        (.reduceSum ⟨0, by simp⟩ false (.ref .real [TILE_N] "e")) hAgT8'
        (evalOp_ex_reduceSum ⟨0, by simp⟩ false ⟨eV, by simp [t8₁, BlockState.setReg]⟩)
      let t9₁ := t8₁.setReg "z" .real [] zV; let t9₂ := t8₂.setReg "z" .real [] zV
      have hAgT9' : t9₁.AgreeOn _ t9₂ := hAgT9
      obtain ⟨outV, hOut1, hOut2, hAgT10⟩ := stepStmt_assign_opaque_agree (d := .real) "out"
        (.div .real Broadcast.scalarR (.ref .real [TILE_N] "e") (.ref .real [] "z")) hAgT9'
        (evalOp_ex_div ⟨eV, by simp [t9₁, t8₁, BlockState.setReg]⟩ ⟨zV, by simp [t9₁, BlockState.setReg]⟩)
      let t10₁ := t9₁.setReg "out" .real [TILE_N] outV; let t10₂ := t9₂.setReg "out" .real [TILE_N] outV
      have hAgT10' : t10₁.AgreeOn _ t10₂ := hAgT10
      let t11₁ := t10₁.setReg "output_ptrs" .ptr [TILE_N] outPtrV
      let t11₂ := t10₂.setReg "output_ptrs" .ptr [TILE_N] outPtrV
      have hAgT11 : t11₁.AgreeOn _ t11₂ := hAgT10'.setReg _ _ _ outPtrV
      have hOutPtrStep : ∀ bs : BlockState, bs.regs .int [TILE_N] "offset" = some offV →
          stepStmt (.assign .ptr [TILE_N] "output_ptrs"
            (.ptrAdd Broadcast.scalarL (.ptrBase output_ptr) (.castIntToNat (.ref .int [TILE_N] "offset")))) bs =
            some (bs.setReg "output_ptrs" .ptr [TILE_N] outPtrV) := by
        intro bs ho; unfold stepStmt; simp only [evalOp, ho, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (bs.setReg "output_ptrs" .ptr [TILE_N]); apply tile_ext; intro j
        simp only [outPtrV, offV, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Region.cast, Nat.zero_add, Int.toNat_natCast]
      obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, _, hAgF⟩ := stepStmt_store_ptr_mask_agree
        (dt := .real) (sh := [TILE_N])
        (ptr := .ref .ptr [TILE_N] "output_ptrs") (val := .ref .real [TILE_N] "out") (m := .ref .bool [TILE_N] "mask")
        (pv := outPtrV) (vv := outV) (mv := maskV)
        (own := fgFwdInnerOwn output_ptr N TILE_N true pid_m) hAgT11
        (by simp [t11₁, t10₁, BlockState.setReg]) (by simp [t11₂, t10₂, BlockState.setReg])
        (by simp [t11₁, t10₁, t9₁, t8₁, t7₁, t6₁, t5₁, t4₁, mkT4, BlockState.setReg])
        (by simp [t11₂, t10₂, t9₂, t8₂, t7₂, t6₂, t5₂, t4₂, mkT4, BlockState.setReg])
        (by simp [t11₁, BlockState.setReg]) (by simp [t11₂, BlockState.setReg])
        (fun j ha => by
          have hn : j.1.val < N := by simpa [maskV, decide_eq_true_eq] using ha
          exact ⟨rfl, j.1.val, lt_min j.1.isLt hn, rfl⟩)
      have hTB1 : stepStmts tBranch s1₁ = some F₁ := by
        rw [← List.take_append_drop 4 tBranch, stepStmts.append_some hT4_1]
        dsimp only [tBranch, List.drop]
        rw [stepStmts.cons_some (s' := t5₁) (by unfold stepStmt; rw [hLd1]; rfl)]
        rw [stepStmts.cons_some (s' := t6₁) hInp1, stepStmts.cons_some (s' := t7₁) hM1]
        rw [stepStmts.cons_some (s' := t8₁) hE1, stepStmts.cons_some (s' := t9₁) hZ1]
        rw [stepStmts.cons_some (s' := t10₁) hOut1]
        rw [stepStmts.cons_some (s' := t11₁) (hOutPtrStep t10₁ (by simp [t10₁, t9₁, t8₁, t7₁, t6₁, t5₁, t4₁, mkT4, BlockState.setReg]))]
        rw [stepStmts.cons_some (s' := F₁) hSt1, stepStmts.nil]
      have hTB2 : stepStmts tBranch s1₂ = some F₂ := by
        rw [← List.take_append_drop 4 tBranch, stepStmts.append_some hT4_2]
        dsimp only [tBranch, List.drop]
        rw [stepStmts.cons_some (s' := t5₂) (by unfold stepStmt; rw [hLd2]; rfl)]
        rw [stepStmts.cons_some (s' := t6₂) hInp2, stepStmts.cons_some (s' := t7₂) hM2]
        rw [stepStmts.cons_some (s' := t8₂) hE2, stepStmts.cons_some (s' := t9₂) hZ2]
        rw [stepStmts.cons_some (s' := t10₂) hOut2]
        rw [stepStmts.cons_some (s' := t11₂) (hOutPtrStep t10₂ (by simp [t10₂, t9₂, t8₂, t7₂, t6₂, t5₂, t4₂, mkT4, BlockState.setReg]))]
        rw [stepStmts.cons_some (s' := F₂) hSt2, stepStmts.nil]
      have hStitch : ∀ bs F, bs.pids 0 = pid_m → stepStmts tBranch (bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))) = some F →
          exec kn bs = some F := by
        intro bs F h0 htb
        change stepStmts kn.body bs = some F
        rw [← List.take_append_drop 1 kn.body, stepStmts.append_some
          (show stepStmts (kn.body.take 1) bs = some (bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))) by
            dsimp only [kn, forward_inner, forward_inner_kernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
              ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
              ComputeDType.eraseDType, Except.bind, bind, List.take]
            rw [stepStmts.cons_some (s' := bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int)))
              (by simp [stepStmt, evalOp, h0]), stepStmts.nil])]
        obtain ⟨eb, hD⟩ : ∃ eb, kn.body.drop 1 = [.ifThenElse (.constBool true) tBranch eb] := ⟨_, rfl⟩
        rw [hD, stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp])]; exact htb), stepStmts.nil]
      refine ⟨F₁, F₂, hStitch st₁ F₁ hp0 hTB1, hStitch st₂ F₂ (by rw [← hAg.pids]; exact hp0) hTB2, hW1, hW2,
        agreeOn_mono hAgF fun r o ho => ?_⟩
      rcases ho with ⟨hr, n, hn, ho⟩
      exact Or.inr ⟨⟨⟨n, lt_of_lt_of_le hn (Nat.min_le_left _ _)⟩, PUnit.unit⟩,
        by simp [maskV, lt_of_lt_of_le hn (Nat.min_le_right _ _)], Prod.ext hr.symm ho.symm⟩
    ·
      have hNPos : 0 < N := hN rfl
      let q : Nat := (N + TILE_N - 1) / TILE_N
      have hqPos : 1 ≤ q := Nat.div_pos (by omega) hTN
      let pm : Nat := (q - 1) * TILE_N
      have hPmInt : (q : Int) * (TILE_N : Int) - (TILE_N : Int) = (pm : Int) := by
        dsimp only [pm]
        have h1 : q = (q - 1) + 1 := by omega
        (conv_lhs => rw [h1]); push_cast; ring
      have hPmLtN : pm < N := by
        dsimp only [pm, q]
        have h1 : ((N + TILE_N - 1) / TILE_N) * TILE_N ≤ N + TILE_N - 1 := by
          rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
        have h2 : ((N + TILE_N - 1) / TILE_N - 1 + 1) * TILE_N = ((N + TILE_N - 1) / TILE_N) * TILE_N := by
          congr 1; omega
        simp only [Nat.add_mul, Nat.one_mul] at h2; omega
      have hNLePmAdd : N ≤ pm + TILE_N := by
        have h1 : N ≤ q * TILE_N := nat_le_cdiv_mul' N TILE_N hTN
        have h2 : pm + TILE_N = q * TILE_N := by
          dsimp only [pm]
          have hq : (q - 1 + 1) * TILE_N = q * TILE_N := by congr 1; omega
          simp only [Nat.add_mul, Nat.one_mul] at hq; exact hq
        omega
      let m0V : Tile .real [TILE_N] := ⟨fun _ => some (-340282346638528859811704183484516925440.0)⟩
      let z0V : Tile .real [TILE_N] := ⟨fun _ => some 0.0⟩
      let e4₁ := (((s1₁.setReg "m" .real [TILE_N] m0V).setReg "z" .real [TILE_N] z0V).setReg
        "input_ptr" .ptr [] (Tile.scalar (input_ptr, pid_m * N))).setReg
        "output_ptr" .ptr [] (Tile.scalar (output_ptr, pid_m * N))
      let e4₂ := (((s1₂.setReg "m" .real [TILE_N] m0V).setReg "z" .real [TILE_N] z0V).setReg
        "input_ptr" .ptr [] (Tile.scalar (input_ptr, pid_m * N))).setReg
        "output_ptr" .ptr [] (Tile.scalar (output_ptr, pid_m * N))
      have hAgE4 : e4₁.AgreeOn _ e4₂ := (((hAg1.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      let e8₁ := (((e4₁.setReg "__veritile_statement_jit_0" .int [] (Tile.scalar (N : Int))).setReg
        "__veritile_statement_jit_1" .nat [] (Tile.scalar TILE_N)).setReg
        "__veritile_statement_jit_2" .int [] (Tile.scalar (pm : Int))).setReg "previous_multiple" .int [] (Tile.scalar (pm : Int))
      let e8₂ := (((e4₂.setReg "__veritile_statement_jit_0" .int [] (Tile.scalar (N : Int))).setReg
        "__veritile_statement_jit_1" .nat [] (Tile.scalar TILE_N)).setReg
        "__veritile_statement_jit_2" .int [] (Tile.scalar (pm : Int))).setReg "previous_multiple" .int [] (Tile.scalar (pm : Int))
      have hPrev1 : stepStmts (fgPrevMultipleStmts "__veritile_statement_jit_0" "__veritile_statement_jit_1" "__veritile_statement_jit_2" N TILE_N) e4₁ = some e8₁ := by
        dsimp only [e8₁]; rw [← hPmInt]
        exact fg_prev_multiple_of_eval "__veritile_statement_jit_0" "__veritile_statement_jit_1" "__veritile_statement_jit_2" (by decide) N TILE_N hTN e4₁
      have hPrev2 : stepStmts (fgPrevMultipleStmts "__veritile_statement_jit_0" "__veritile_statement_jit_1" "__veritile_statement_jit_2" N TILE_N) e4₂ = some e8₂ := by
        dsimp only [e8₂]; rw [← hPmInt]
        exact fg_prev_multiple_of_eval "__veritile_statement_jit_0" "__veritile_statement_jit_1" "__veritile_statement_jit_2" (by decide) N TILE_N hTN e4₂
      have hAgE8 : e8₁.AgreeOn _ e8₂ := (((hAgE4.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      -- Loop 1: 0 .. pm
      obtain ⟨e9₁, e9₂, m1V, z1V, hL1_1, hL1_2, hMem1, hMem2, hIn9, hOut9, hPm9, hM9, hZ9, hAgE9⟩ :=
        fg_fwd_inner_loop1_lockstep input_ptr output_ptr N TILE_N pid_m hTN hNPos (q - 1) 0 (by omega) (Nat.zero_le _)
          e8₁ e8₂ m0V z0V hAgE8
          (by simp [e8₁, e4₁]) (by simp [e8₁, e4₁])
          (by simp [e8₁, pm, q])
          (by simp [e8₁, e4₁]) (by simp [e8₁, e4₁])
      -- Loop 2: pm .. N (single iteration since pm < N ≤ pm + TILE_N)
      let l2u0₁ := e9₁.setReg "start_n" .int [] (Tile.scalar (pm : Int))
      let l2u0₂ := e9₂.setReg "start_n" .int [] (Tile.scalar (pm : Int))
      have hAgL2_0 : l2u0₁.AgreeOn _ l2u0₂ := hAgE9.setReg _ _ _ _
      let pmNOffV : Tile .int [TILE_N] := ⟨fun j => ((pm + j.1.val : Nat) : Int)⟩
      let pmMaskV : Tile .bool [TILE_N] := ⟨fun j => decide (pm + j.1.val < N)⟩
      let pmInPtrV : Tile .ptr [TILE_N] := ⟨fun j => (input_ptr, pid_m * N + (pm + j.1.val))⟩
      let pmOutPtrV : Tile .ptr [TILE_N] := ⟨fun j => (output_ptr, pid_m * N + (pm + j.1.val))⟩
      let l2u1₁ := l2u0₁.setReg "n_offsets" .int [TILE_N] pmNOffV
      let l2u1₂ := l2u0₂.setReg "n_offsets" .int [TILE_N] pmNOffV
      let l2u2₁ := l2u1₁.setReg "mask" .bool [TILE_N] pmMaskV
      let l2u2₂ := l2u1₂.setReg "mask" .bool [TILE_N] pmMaskV
      have hAgL2_2 : l2u2₁.AgreeOn _ l2u2₂ := (hAgL2_0.setReg _ _ _ _).setReg _ _ _ _
      have hPmPtrEval : ∀ (bs : BlockState) (rn : RegName) (reg : RegionName),
          bs.regs .ptr [] rn = some (Tile.scalar (reg, pid_m * N)) →
          bs.regs .int [TILE_N] "n_offsets" = some pmNOffV →
          evalOp (.ptrAdd Broadcast.scalarL (.ref .ptr [] rn) (.castIntToNat (.ref .int [TILE_N] "n_offsets"))) bs =
            some ⟨fun j => (reg, pid_m * N + (pm + j.1.val))⟩ := by
        intro bs rn reg hr hn; unfold evalOp; simp only [evalOp, hr, hn, Bind.bind, Option.bind, Option.some.injEq]
        apply tile_ext; intro j; simp only [pmNOffV, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Int.toNat_natCast]
      have hNegInf : ∀ bs : BlockState, evalOp (.broadcast .negInf [TILE_N]) bs = some ⟨fun _ => none⟩ := fun _ => by
        unfold evalOp; unfold evalOp; rfl
      obtain ⟨l2InpV, hL2Inp1, hL2Inp2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [TILE_N])
        (ptr := .ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets")))
        (m := .ref .bool [TILE_N] "mask") (oth := .broadcast .negInf [TILE_N]) (pad := .zero)
        (pv := pmInPtrV) (mv := pmMaskV) (ov := ⟨fun _ => none⟩)
        (hPmPtrEval l2u2₁ "input_ptr" input_ptr (by simp [l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hIn9]) (by simp [l2u2₁, l2u1₁, BlockState.setReg]))
        (hPmPtrEval l2u2₂ "input_ptr" input_ptr (by rw [← hAgL2_2.regs]; simp [l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hIn9]) (by simp [l2u2₂, l2u1₂, BlockState.setReg]))
        (by simp [l2u2₁, BlockState.setReg]) (by simp [l2u2₂, BlockState.setReg])
        (hNegInf l2u2₁) (hNegInf l2u2₂)
        (fun j ha => by
          have hn : pm + j.1.val < N := by simpa [pmMaskV, decide_eq_true_eq] using ha
          exact hAgL2_2.mem ⟨rfl, pm + j.1.val, hn, rfl⟩)
      let l2u3₁ := l2u2₁.setReg "inp" .real [TILE_N] l2InpV; let l2u3₂ := l2u2₂.setReg "inp" .real [TILE_N] l2InpV
      have hAgL2_3 : l2u3₁.AgreeOn _ l2u3₂ := hAgL2_2.setReg _ _ _ l2InpV
      obtain ⟨m2V, hL2M1, hL2M2, hAgL2_4⟩ := stepStmt_assign_opaque_agree (d := .real) "m_new"
        (.maximumFloat .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "inp")) hAgL2_3
        (evalOp_ex_maximumFloat (d := .real) ⟨m1V, by simp [l2u3₁, l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hM9]⟩ ⟨l2InpV, by simp [l2u3₁, BlockState.setReg]⟩)
      let l2u4₁ := l2u3₁.setReg "m_new" .real [TILE_N] m2V; let l2u4₂ := l2u3₂.setReg "m_new" .real [TILE_N] m2V
      have hAgL2_4' : l2u4₁.AgreeOn _ l2u4₂ := hAgL2_4
      obtain ⟨z2V, hL2Z1, hL2Z2, hAgL2_5⟩ := stepStmt_assign_opaque_agree (d := .real) "z"
        (.add .real Broadcast.nil.consSame
          (.mul .real Broadcast.nil.consSame (.ref .real [TILE_N] "z")
            (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "m_new"))))
          (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "inp") (.ref .real [TILE_N] "m_new")))) hAgL2_4'
        (evalOp_ex_add
          (evalOp_ex_mul ⟨z1V, by simp [l2u4₁, l2u3₁, l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hZ9]⟩
            (evalOp_ex_exp (evalOp_ex_sub ⟨m1V, by simp [l2u4₁, l2u3₁, l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hM9]⟩ ⟨m2V, by simp [l2u4₁, BlockState.setReg]⟩)))
          (evalOp_ex_exp (evalOp_ex_sub ⟨l2InpV, by simp [l2u4₁, l2u3₁, BlockState.setReg]⟩ ⟨m2V, by simp [l2u4₁, BlockState.setReg]⟩)))
      let l2u5₁ := l2u4₁.setReg "z" .real [TILE_N] z2V; let l2u5₂ := l2u4₂.setReg "z" .real [TILE_N] z2V
      let e10₁ := l2u5₁.setReg "m" .real [TILE_N] m2V; let e10₂ := l2u5₂.setReg "m" .real [TILE_N] m2V
      have hAgE10 : e10₁.AgreeOn _ e10₂ := hAgL2_5.setReg _ _ _ m2V
      have hL2Step : ∀ e9 l2u0 l2u1 l2u2 l2u3 l2u4 l2u5 e10,
          l2u0 = e9.setReg "start_n" .int [] (Tile.scalar (pm : Int)) →
          l2u1 = l2u0.setReg "n_offsets" .int [TILE_N] pmNOffV →
          l2u2 = l2u1.setReg "mask" .bool [TILE_N] pmMaskV →
          l2u3 = l2u2.setReg "inp" .real [TILE_N] l2InpV →
          l2u4 = l2u3.setReg "m_new" .real [TILE_N] m2V →
          l2u5 = l2u4.setReg "z" .real [TILE_N] z2V →
          e10 = l2u5.setReg "m" .real [TILE_N] m2V →
          evalOp (.load .real (.ptr (.ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets"))))
            (.maskOther (.ref .bool [TILE_N] "mask") (.broadcast .negInf [TILE_N]))) l2u2 = some l2InpV →
          stepStmt (.assign .real [TILE_N] "m_new" (.maximumFloat .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "inp"))) l2u3 = some l2u4 →
          stepStmt (.assign .real [TILE_N] "z"
            (.add .real Broadcast.nil.consSame
              (.mul .real Broadcast.nil.consSame (.ref .real [TILE_N] "z")
                (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "m") (.ref .real [TILE_N] "m_new"))))
              (.exp (.sub .real Broadcast.nil.consSame (.ref .real [TILE_N] "inp") (.ref .real [TILE_N] "m_new"))))) l2u4 = some l2u5 →
          stepForRangeIntAux "start_n" (pm : Int) (N : Int) TILE_N (fgFwdInnerLoop2Body N TILE_N) e9 = some e10 := by
        intro e9 l2u0 l2u1 l2u2 l2u3 l2u4 l2u5 e10 h0 h1 h2 h3 h4 h5 h6 hli hmn hz
        rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hPmLtN)]
        have hBody : stepStmts (fgFwdInnerLoop2Body N TILE_N) l2u0 = some e10 := by
          dsimp only [fgFwdInnerLoop2Body]
          rw [stepStmts.cons_some (s' := l2u1) (by
            rw [h1]; have hs : l2u0.regs .int [] "start_n" = some (Tile.scalar (pm : Int)) := by rw [h0]; simp [BlockState.setReg]
            unfold stepStmt; simp only [evalOp, hs, Bind.bind, Option.bind, Option.some.injEq]
            apply congrArg (l2u0.setReg "n_offsets" .int [TILE_N]); apply tile_ext; intro j
            simp only [pmNOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec, NumericDType.add, Int.ofNat_eq_natCast, ← Int.natCast_add])]
          rw [stepStmts.cons_some (s' := l2u2) (by
            rw [h2]; have hno : l2u1.regs .int [TILE_N] "n_offsets" = some pmNOffV := by rw [h1]; simp [BlockState.setReg]
            unfold stepStmt; simp only [evalOp, hno, Bind.bind, Option.bind, Option.some.injEq]
            apply congrArg (l2u1.setReg "mask" .bool [TILE_N]); apply tile_ext; intro j
            simp only [pmMaskV, pmNOffV, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, ComparableDType.lt, decide_eq_decide]
            change (((pm + j.1.val : Nat) : Int) < (N : Int)) ↔ (pm + j.1.val < N); omega)]
          rw [stepStmts.cons_some (s' := l2u3) (by rw [h3]; unfold stepStmt; rw [hli]; rfl)]
          rw [stepStmts.cons_some (s' := l2u4) hmn, stepStmts.cons_some (s' := l2u5) hz]
          rw [stepStmts.cons_some (s' := e10) (by rw [h6]; simp [stepStmt, h5, h4, BlockState.setReg]), stepStmts.nil]
        rw [← h0, hBody]; dsimp only
        rw [stepForRangeIntAux_ge (Nat.ne_of_gt hTN) (by have := hNLePmAdd; omega)]
      have hL2_1 := hL2Step e9₁ l2u0₁ l2u1₁ l2u2₁ l2u3₁ l2u4₁ l2u5₁ e10₁ rfl rfl rfl rfl rfl rfl rfl hL2Inp1 hL2M1 hL2Z1
      have hL2_2 := hL2Step e9₂ l2u0₂ l2u1₂ l2u2₂ l2u3₂ l2u4₂ l2u5₂ e10₂ rfl rfl rfl rfl rfl rfl rfl hL2Inp2 hL2M2 hL2Z2
      -- Reduction + 2nd prev_multiple_of
      obtain ⟨mRedV, hMR1, hMR2, hAgE11⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := []) "m_reduced"
        (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N] "m")) hAgE10
        (evalOp_ex_reduceMax ⟨0, by simp⟩ false (by simpa [TileShape.axisDim] using hTN) ⟨m2V, by simp [e10₁, BlockState.setReg]⟩)
      let e11₁ := e10₁.setReg "m_reduced" .real [] mRedV; let e11₂ := e10₂.setReg "m_reduced" .real [] mRedV
      have hAgE11' : e11₁.AgreeOn _ e11₂ := hAgE11
      obtain ⟨zRedV, hZR1, hZR2, hAgE12⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := []) "z"
        (.reduceSum ⟨0, by simp⟩ false
          (.mul .real Broadcast.nil.consSame (.ref .real [TILE_N] "z")
            (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "m") (.ref .real [] "m_reduced"))))) hAgE11'
        (evalOp_ex_reduceSum (sh := [TILE_N]) ⟨0, by simp⟩ false (evalOp_ex_mul
          ⟨z2V, by simp [e11₁, e10₁, l2u5₁, BlockState.setReg]⟩
          (evalOp_ex_exp (evalOp_ex_sub ⟨m2V, by simp [e11₁, e10₁, BlockState.setReg]⟩ ⟨mRedV, by simp [e11₁, BlockState.setReg]⟩))))
      let e12₁ := e11₁.setReg "z" .real [] zRedV; let e12₂ := e11₂.setReg "z" .real [] zRedV
      let e13₁ := e12₁.setReg "m" .real [] mRedV; let e13₂ := e12₂.setReg "m" .real [] mRedV
      have hAgE13 : e13₁.AgreeOn _ e13₂ := hAgE12.setReg _ _ _ mRedV
      let e17₁ := (((e13₁.setReg "__veritile_statement_jit_3" .int [] (Tile.scalar (N : Int))).setReg
        "__veritile_statement_jit_4" .nat [] (Tile.scalar TILE_N)).setReg
        "__veritile_statement_jit_5" .int [] (Tile.scalar (pm : Int))).setReg "previous_multiple" .int [] (Tile.scalar (pm : Int))
      let e17₂ := (((e13₂.setReg "__veritile_statement_jit_3" .int [] (Tile.scalar (N : Int))).setReg
        "__veritile_statement_jit_4" .nat [] (Tile.scalar TILE_N)).setReg
        "__veritile_statement_jit_5" .int [] (Tile.scalar (pm : Int))).setReg "previous_multiple" .int [] (Tile.scalar (pm : Int))
      have hPrev3 : stepStmts (fgPrevMultipleStmts "__veritile_statement_jit_3" "__veritile_statement_jit_4" "__veritile_statement_jit_5" N TILE_N) e13₁ = some e17₁ := by
        dsimp only [e17₁]; rw [← hPmInt]
        exact fg_prev_multiple_of_eval "__veritile_statement_jit_3" "__veritile_statement_jit_4" "__veritile_statement_jit_5" (by decide) N TILE_N hTN e13₁
      have hPrev4 : stepStmts (fgPrevMultipleStmts "__veritile_statement_jit_3" "__veritile_statement_jit_4" "__veritile_statement_jit_5" N TILE_N) e13₂ = some e17₂ := by
        dsimp only [e17₂]; rw [← hPmInt]
        exact fg_prev_multiple_of_eval "__veritile_statement_jit_3" "__veritile_statement_jit_4" "__veritile_statement_jit_5" (by decide) N TILE_N hTN e13₂
      have hAgE17 : e17₁.AgreeOn _ e17₂ := (((hAgE13.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      -- Loop 3: forRange "start_n" 0 TILE_N TILE_N (1 iteration: start_n = 0, covers [pm, N))
      let l3u0₁ := e17₁.setReg "start_n" .nat [] (Tile.scalar 0)
      let l3u0₂ := e17₂.setReg "start_n" .nat [] (Tile.scalar 0)
      let l3u1₁ := l3u0₁.setReg "n_offsets" .int [TILE_N] pmNOffV
      let l3u1₂ := l3u0₂.setReg "n_offsets" .int [TILE_N] pmNOffV
      let l3u2₁ := l3u1₁.setReg "mask" .bool [TILE_N] pmMaskV
      let l3u2₂ := l3u1₂.setReg "mask" .bool [TILE_N] pmMaskV
      have hAgL3_2 : l3u2₁.AgreeOn _ l3u2₂ := ((hAgE17.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨l3InpV, hL3Inp1, hL3Inp2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [TILE_N])
        (ptr := .ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets")))
        (m := .ref .bool [TILE_N] "mask") (oth := .broadcast .negInf [TILE_N]) (pad := .zero)
        (pv := pmInPtrV) (mv := pmMaskV) (ov := ⟨fun _ => none⟩)
        (hPmPtrEval l3u2₁ "input_ptr" input_ptr (by simp [l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, e12₁, e11₁, e10₁, l2u5₁, l2u4₁, l2u3₁, l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hIn9]) (by simp [l3u2₁, l3u1₁, BlockState.setReg]))
        (hPmPtrEval l3u2₂ "input_ptr" input_ptr (by rw [← hAgL3_2.regs]; simp [l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, e12₁, e11₁, e10₁, l2u5₁, l2u4₁, l2u3₁, l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hIn9]) (by simp [l3u2₂, l3u1₂, BlockState.setReg]))
        (by simp [l3u2₁, BlockState.setReg]) (by simp [l3u2₂, BlockState.setReg])
        (hNegInf l3u2₁) (hNegInf l3u2₂)
        (fun j ha => by
          have hn : pm + j.1.val < N := by simpa [pmMaskV, decide_eq_true_eq] using ha
          exact hAgL3_2.mem ⟨rfl, pm + j.1.val, hn, rfl⟩)
      let l3u3₁ := l3u2₁.setReg "inp" .real [TILE_N] l3InpV; let l3u3₂ := l3u2₂.setReg "inp" .real [TILE_N] l3InpV
      have hAgL3_3 : l3u3₁.AgreeOn _ l3u3₂ := hAgL3_2.setReg _ _ _ l3InpV
      obtain ⟨l3OV, hL3O1, hL3O2, hAgL3_4⟩ := stepStmt_assign_opaque_agree (d := .real) "o"
        (.div .real Broadcast.scalarR
          (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "inp") (.ref .real [] "m")))
          (.ref .real [] "z")) hAgL3_3
        (evalOp_ex_div
          (evalOp_ex_exp (evalOp_ex_sub ⟨l3InpV, by simp [l3u3₁, BlockState.setReg]⟩
            ⟨mRedV, by simp [l3u3₁, l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, BlockState.setReg]⟩))
          ⟨zRedV, by simp [l3u3₁, l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, e12₁, BlockState.setReg]⟩)
      let l3u4₁ := l3u3₁.setReg "o" .real [TILE_N] l3OV; let l3u4₂ := l3u3₂.setReg "o" .real [TILE_N] l3OV
      have hAgL3_4' : l3u4₁.AgreeOn _ l3u4₂ := hAgL3_4
      obtain ⟨e18₁, e18₂, hL3St1, hL3St2, hL3W1, hL3W2, hR18, hAgE18⟩ := stepStmt_store_ptr_mask_agree
        (dt := .real) (sh := [TILE_N])
        (ptr := .ptrAdd Broadcast.scalarL (.ref .ptr [] "output_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets")))
        (val := .ref .real [TILE_N] "o") (m := .ref .bool [TILE_N] "mask")
        (pv := pmOutPtrV) (vv := l3OV) (mv := pmMaskV)
        (own := fgFwdInnerOwn output_ptr N TILE_N false pid_m) hAgL3_4'
        (by simp [l3u4₁, BlockState.setReg]) (by simp [l3u4₂, BlockState.setReg])
        (by simp [l3u4₁, l3u3₁, l3u2₁, BlockState.setReg]) (by simp [l3u4₂, l3u3₂, l3u2₂, BlockState.setReg])
        (hPmPtrEval l3u4₁ "output_ptr" output_ptr (by simp [l3u4₁, l3u3₁, l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, e12₁, e11₁, e10₁, l2u5₁, l2u4₁, l2u3₁, l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hOut9]) (by simp [l3u4₁, l3u3₁, l3u2₁, l3u1₁, BlockState.setReg]))
        (hPmPtrEval l3u4₂ "output_ptr" output_ptr (by rw [← hAgL3_4'.regs]; simp [l3u4₁, l3u3₁, l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, e12₁, e11₁, e10₁, l2u5₁, l2u4₁, l2u3₁, l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hOut9]) (by simp [l3u4₂, l3u3₂, l3u2₂, l3u1₂, BlockState.setReg]))
        (fun j ha => by
          have hn : pm + j.1.val < N := by simpa [pmMaskV, decide_eq_true_eq] using ha
          exact ⟨rfl, pm + j.1.val, hn, rfl⟩)
      have hL3Step : ∀ e17 l3u0 l3u1 l3u2 l3u3 l3u4 e18,
          l3u0 = e17.setReg "start_n" .nat [] (Tile.scalar 0) →
          l3u1 = l3u0.setReg "n_offsets" .int [TILE_N] pmNOffV →
          l3u2 = l3u1.setReg "mask" .bool [TILE_N] pmMaskV →
          l3u3 = l3u2.setReg "inp" .real [TILE_N] l3InpV →
          l3u4 = l3u3.setReg "o" .real [TILE_N] l3OV →
          e17.regs .int [] "previous_multiple" = some (Tile.scalar (pm : Int)) →
          evalOp (.load .real (.ptr (.ptrAdd Broadcast.scalarL (.ref .ptr [] "input_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets"))))
            (.maskOther (.ref .bool [TILE_N] "mask") (.broadcast .negInf [TILE_N]))) l3u2 = some l3InpV →
          stepStmt (.assign .real [TILE_N] "o"
            (.div .real Broadcast.scalarR (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "inp") (.ref .real [] "m")))
              (.ref .real [] "z"))) l3u3 = some l3u4 →
          stepStmt (.store .real [TILE_N]
            (.ptr (.ptrAdd Broadcast.scalarL (.ref .ptr [] "output_ptr") (.castIntToNat (.ref .int [TILE_N] "n_offsets"))))
            (.ref .real [TILE_N] "o") (.mask (.ref .bool [TILE_N] "mask"))) l3u4 = some e18 →
          stepStmt (.forRange "start_n" 0 TILE_N TILE_N (fgFwdInnerLoop3Body N TILE_N)) e17 = some e18 := by
        intro e17 l3u0 l3u1 l3u2 l3u3 l3u4 e18 h0 h1 h2 h3 h4 hpm17 hli ho hst
        simp only [stepStmt]
        rw [stepForRangeAux_lt (Nat.ne_of_gt hTN) hTN]
        have hBody : stepStmts (fgFwdInnerLoop3Body N TILE_N) l3u0 = some e18 := by
          dsimp only [fgFwdInnerLoop3Body]
          rw [stepStmts.cons_some (s' := l3u1) (by
            rw [h1]
            have hpm0 : l3u0.regs .int [] "previous_multiple" = some (Tile.scalar (pm : Int)) := by rw [h0]; simp [BlockState.setReg, hpm17]
            have hsn0 : l3u0.regs .nat [] "start_n" = some (Tile.scalar 0) := by rw [h0]; simp [BlockState.setReg]
            unfold stepStmt; simp only [evalOp, hpm0, hsn0, Bind.bind, Option.bind, Option.some.injEq]
            apply congrArg (l3u0.setReg "n_offsets" .int [TILE_N]); apply tile_ext; intro j
            simp only [pmNOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec, NumericDType.add, NumericDType.sub, Int.ofNat_eq_natCast, Int.ofNat_zero, Int.sub_zero]; exact (Int.natCast_add _ _).symm)]
          rw [stepStmts.cons_some (s' := l3u2) (by
            rw [h2]; have hno : l3u1.regs .int [TILE_N] "n_offsets" = some pmNOffV := by rw [h1]; simp [BlockState.setReg]
            unfold stepStmt; simp only [evalOp, hno, Bind.bind, Option.bind, Option.some.injEq]
            apply congrArg (l3u1.setReg "mask" .bool [TILE_N]); apply tile_ext; intro j
            simp only [pmMaskV, pmNOffV, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, ComparableDType.lt, decide_eq_decide]
            change (((pm + j.1.val : Nat) : Int) < (N : Int)) ↔ (pm + j.1.val < N); omega)]
          rw [stepStmts.cons_some (s' := l3u3) (by rw [h3]; unfold stepStmt; rw [hli]; rfl)]
          rw [stepStmts.cons_some (s' := l3u4) ho, stepStmts.cons_some (s' := e18) hst, stepStmts.nil]
        rw [← h0, hBody]; dsimp only
        rw [Nat.zero_add, stepForRangeAux_ge (Nat.ne_of_gt hTN) (le_refl _)]
      have hL3_1 := hL3Step e17₁ l3u0₁ l3u1₁ l3u2₁ l3u3₁ l3u4₁ e18₁ rfl rfl rfl rfl rfl (by simp [e17₁, BlockState.setReg]) hL3Inp1 hL3O1 hL3St1
      have hL3_2 := hL3Step e17₂ l3u0₂ l3u1₂ l3u2₂ l3u3₂ l3u4₂ e18₂ rfl rfl rfl rfl rfl (by simp [e17₂, BlockState.setReg]) hL3Inp2 hL3O2 hL3St2
      -- Loop 4: TILE_N .. N (covers [0, pm))
      have hAgE18' : e18₁.AgreeOn (fun r o => fgFwdInnerRead input_ptr N TILE_N false pid_m (r, o) ∨
          (r = output_ptr ∧ ∃ n, (q - 1) * TILE_N ≤ n ∧ n < N ∧ o = pid_m * N + n)) e18₂ :=
        agreeOn_mono hAgE18 fun r o ho => by
          rcases ho with hRd | ⟨hr, n, hnGe, hnN, ho⟩
          · exact Or.inl hRd
          · have hlt : n - pm < TILE_N := by dsimp only [pm] at hNLePmAdd ⊢; omega
            have hEqN : pm + (n - pm) = n := by dsimp only [pm]; omega
            refine Or.inr ⟨⟨⟨n - pm, hlt⟩, PUnit.unit⟩, by simp [pmMaskV, hEqN, hnN], Prod.ext hr.symm ?_⟩
            simp [pmOutPtrV, hEqN, ho]
      obtain ⟨F₁, F₂, hL4_1, hL4_2, hL4W1, hL4W2, hAgF⟩ :=
        fg_fwd_inner_loop4_lockstep output_ptr input_ptr N TILE_N pid_m hTN hNPos mRedV zRedV
          (q - 1) 1 (by omega) (le_refl 1) hqPos e18₁ e18₂ hAgE18'
          (by rw [hR18]; simp [l3u4₁, l3u3₁, l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, e12₁, e11₁, e10₁, l2u5₁, l2u4₁, l2u3₁, l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hIn9])
          (by rw [hR18]; simp [l3u4₁, l3u3₁, l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, e12₁, e11₁, e10₁, l2u5₁, l2u4₁, l2u3₁, l2u2₁, l2u1₁, l2u0₁, BlockState.setReg, hOut9])
          (by rw [hR18]; simp [l3u4₁, l3u3₁, l3u2₁, l3u1₁, l3u0₁, e17₁, pm, q])
          (by rw [hR18]; simp [l3u4₁, l3u3₁, l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, BlockState.setReg])
          (by rw [hR18]; simp [l3u4₁, l3u3₁, l3u2₁, l3u1₁, l3u0₁, e17₁, e13₁, e12₁, BlockState.setReg])
      let eBranch : List Stmt :=
        [ .assign .real [TILE_N] "m" (.full [TILE_N] (.const (-340282346638528859811704183484516925440.0)))
        , .assign .real [TILE_N] "z" (.full [TILE_N] (.const 0.0))
        , .assign .ptr [] "input_ptr" (.ptrAdd Broadcast.nil (.ptrBase input_ptr) (.castIntToNat (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int)))))
        , .assign .ptr [] "output_ptr" (.ptrAdd Broadcast.nil (.ptrBase output_ptr) (.castIntToNat (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))))) ] ++
        fgPrevMultipleStmts "__veritile_statement_jit_0" "__veritile_statement_jit_1" "__veritile_statement_jit_2" N TILE_N ++
        [ .forRangeInt "start_n" (.castNatToInt (.constNat 0)) (.ref .int [] "previous_multiple") (.constNat TILE_N) (fgFwdInnerLoop1Body TILE_N)
        , .forRangeInt "start_n" (.ref .int [] "previous_multiple") (.constInt (N : Int)) (.constNat TILE_N) (fgFwdInnerLoop2Body N TILE_N)
        , .assign .real [] "m_reduced" (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N] "m"))
        , .assign .real [] "z"
            (.reduceSum ⟨0, by simp⟩ false
              (.mul .real Broadcast.nil.consSame (.ref .real [TILE_N] "z")
                (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "m") (.ref .real [] "m_reduced")))))
        , .assign .real [] "m" (.ref .real [] "m_reduced") ] ++
        fgPrevMultipleStmts "__veritile_statement_jit_3" "__veritile_statement_jit_4" "__veritile_statement_jit_5" N TILE_N ++
        [ .forRange "start_n" 0 TILE_N TILE_N (fgFwdInnerLoop3Body N TILE_N)
        , .forRangeInt "start_n" (.castNatToInt (.constNat TILE_N)) (.constInt (N : Int)) (.constNat TILE_N) (fgFwdInnerLoop4Body TILE_N) ]
      have hEB : ∀ s1 e4 e8 e9 e10 e11 e12 e13 e17 e18 F,
          s1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          e4 = (((s1.setReg "m" .real [TILE_N] m0V).setReg "z" .real [TILE_N] z0V).setReg
            "input_ptr" .ptr [] (Tile.scalar (input_ptr, pid_m * N))).setReg
            "output_ptr" .ptr [] (Tile.scalar (output_ptr, pid_m * N)) →
          stepStmts (fgPrevMultipleStmts "__veritile_statement_jit_0" "__veritile_statement_jit_1" "__veritile_statement_jit_2" N TILE_N) e4 = some e8 →
          e8.regs .int [] "previous_multiple" = some (Tile.scalar (pm : Int)) →
          stepForRangeIntAux "start_n" 0 (pm : Int) TILE_N (fgFwdInnerLoop1Body TILE_N) e8 = some e9 →
          e9.regs .int [] "previous_multiple" = some (Tile.scalar (pm : Int)) →
          stepForRangeIntAux "start_n" (pm : Int) (N : Int) TILE_N (fgFwdInnerLoop2Body N TILE_N) e9 = some e10 →
          stepStmt (.assign .real [] "m_reduced" (.reduceMax ⟨0, by simp⟩ false (.ref .real [TILE_N] "m"))) e10 = some e11 →
          stepStmt (.assign .real [] "z"
            (.reduceSum ⟨0, by simp⟩ false
              (.mul .real Broadcast.nil.consSame (.ref .real [TILE_N] "z")
                (.exp (.sub .real Broadcast.scalarR (.ref .real [TILE_N] "m") (.ref .real [] "m_reduced")))))) e11 = some e12 →
          e13 = e12.setReg "m" .real [] mRedV →
          e12.regs .real [] "m_reduced" = some mRedV →
          stepStmts (fgPrevMultipleStmts "__veritile_statement_jit_3" "__veritile_statement_jit_4" "__veritile_statement_jit_5" N TILE_N) e13 = some e17 →
          stepStmt (.forRange "start_n" 0 TILE_N TILE_N (fgFwdInnerLoop3Body N TILE_N)) e17 = some e18 →
          stepForRangeIntAux "start_n" (TILE_N : Int) (N : Int) TILE_N (fgFwdInnerLoop4Body TILE_N) e18 = some F →
          stepStmts eBranch s1 = some F := by
        intro s1 e4 e8 e9 e10 e11 e12 e13 e17 e18 F hpm1 he4 hpr1 hpm8 hl1 hpm9 hl2 hmr hzr he13 hmr12 hpr2 hl3 hl4
        dsimp only [eBranch]
        rw [List.append_assoc, List.append_assoc, List.append_assoc]
        rw [stepStmts.append_some (s' := e4) (by
          let q1 := s1.setReg "m" .real [TILE_N] m0V
          let q2 := q1.setReg "z" .real [TILE_N] z0V
          let q3 := q2.setReg "input_ptr" .ptr [] (Tile.scalar (input_ptr, pid_m * N))
          rw [stepStmts.cons_some (s' := q1) (by unfold stepStmt; unfold evalOp; simp [q1, m0V])]
          rw [stepStmts.cons_some (s' := q2) (by unfold stepStmt; unfold evalOp; simp [q2, z0V])]
          rw [stepStmts.cons_some (s' := q3) (by
            have hpm2 : q2.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by simp [q2, q1, BlockState.setReg, hpm1]
            unfold stepStmt; simp only [evalOp, hpm2, Bind.bind, Option.bind, Option.some.injEq]
            apply congrArg (q2.setReg "input_ptr" .ptr []); apply tile_ext; intro i; cases i
            simp only [Tile.ptrAdd, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, NumericDType.mul, Region.cast, Nat.zero_add, ← Int.natCast_mul, Int.toNat_natCast])]
          rw [stepStmts.cons_some (s' := e4) (by
            rw [he4]
            have hpm3 : q3.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by simp [q3, q2, q1, BlockState.setReg, hpm1]
            unfold stepStmt; simp only [evalOp, hpm3, Bind.bind, Option.bind, Option.some.injEq]
            apply congrArg (q3.setReg "output_ptr" .ptr []); apply tile_ext; intro i; cases i
            simp only [Tile.ptrAdd, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, NumericDType.mul, Region.cast, Nat.zero_add, ← Int.natCast_mul, Int.toNat_natCast]), stepStmts.nil])]
        rw [stepStmts.append_some hpr1]
        rw [stepStmts.append_some (s' := e13) (by
          rw [stepStmts.cons_some (s' := e9) (by
            rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (pm : Int)) (stepV := TILE_N)
              (by simp [evalOp]) (by simp [hpm8]) (by simp)]; exact hl1)]
          rw [stepStmts.cons_some (s' := e10) (by
            rw [stepStmt_forRangeInt_eq (loV := (pm : Int)) (hiV := (N : Int)) (stepV := TILE_N)
              (by simp [hpm9]) (by simp) (by simp)]; exact hl2)]
          rw [stepStmts.cons_some (s' := e11) hmr, stepStmts.cons_some (s' := e12) hzr]
          rw [stepStmts.cons_some (s' := e13) (by rw [he13]; simp [stepStmt, hmr12, Option.bind]), stepStmts.nil])]
        rw [stepStmts.append_some hpr2]
        rw [stepStmts.cons_some (s' := e18) hl3]
        rw [stepStmts.cons_some (by
          rw [stepStmt_forRangeInt_eq (loV := (TILE_N : Int)) (hiV := (N : Int)) (stepV := TILE_N)
            (by simp [evalOp]) (by simp) (by simp)]; exact hl4), stepStmts.nil]
      have hEB1 := hEB s1₁ e4₁ e8₁ e9₁ e10₁ e11₁ e12₁ e13₁ e17₁ e18₁ F₁
        (by simp [s1₁]) rfl hPrev1 (by simp [e8₁])
        (by simpa using hL1_1) hPm9 hL2_1 hMR1 hZR1 rfl (by simp [e12₁, e11₁])
        hPrev3 hL3_1 (by simpa using hL4_1)
      have hEB2 := hEB s1₂ e4₂ e8₂ e9₂ e10₂ e11₂ e12₂ e13₂ e17₂ e18₂ F₂
        (by simp [s1₂]) rfl hPrev2 (by simp [e8₂])
        (by simpa using hL1_2) (by rw [← hAgE9.regs]; exact hPm9) hL2_2 hMR2 hZR2 rfl
        (by simp [e12₂, e11₂]) hPrev4 hL3_2 (by simpa using hL4_2)
      have hStitch : ∀ bs F, bs.pids 0 = pid_m → stepStmts eBranch (bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))) = some F →
          exec kn bs = some F := by
        intro bs F h0 heb
        change stepStmts kn.body bs = some F
        rw [← List.take_append_drop 1 kn.body, stepStmts.append_some
          (show stepStmts (kn.body.take 1) bs = some (bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))) by
            dsimp only [kn, forward_inner, forward_inner_kernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
              ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
              ComputeDType.eraseDType, Except.bind, bind, List.take]
            rw [stepStmts.cons_some (s' := bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int)))
              (by simp [stepStmt, evalOp, h0]), stepStmts.nil])]
        obtain ⟨tb, hD⟩ : ∃ tb, kn.body.drop 1 = [.ifThenElse (.constBool false) tb eBranch] := ⟨_, rfl⟩
        rw [hD, stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp])]; exact heb), stepStmts.nil]
      refine ⟨F₁, F₂, hStitch st₁ F₁ hp0 hEB1, hStitch st₂ F₂ (by rw [← hAg.pids]; exact hp0) hEB2,
        fun r o hnot => ?_, fun r o hnot => ?_, agreeOn_mono hAgF fun _ _ ho => Or.inr ho⟩
      · have h1 : st₁.mem r o = e18₁.mem r o := by
          have : e17₁.mem = st₁.mem := by
            simp only [e17₁, e13₁, e12₁, e11₁, e10₁, l2u5₁, l2u4₁, l2u3₁, l2u2₁, l2u1₁, l2u0₁,
              BlockState.setReg, hMem1, e8₁, e4₁, s1₁]
          rw [← this]; exact hL3W1 r o hnot
        exact h1.trans (hL4W1 r o hnot)
      · have h2 : st₂.mem r o = e18₂.mem r o := by
          have : e17₂.mem = st₂.mem := by
            simp only [e17₂, e13₂, e12₂, e11₂, e10₂, l2u5₂, l2u4₂, l2u3₂, l2u2₂, l2u1₂, l2u0₂,
              BlockState.setReg, hMem2, e8₂, e4₂, s1₂]
          rw [← this]; exact hL3W2 r o hnot
        exact h2.trans (hL4W2 r o hnot)
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (softmax_flaggems_forward_inner_foot_inBounds output_ptr M N TILE_N ONE_TILE_PER_CTA G_m hGm)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, n1, hn1, ho1⟩
    rcases h₂ with ⟨_, n2, hn2, ho2⟩
    have hn1' : n1 < N := by cases ONE_TILE_PER_CTA; exact hn1; exact lt_of_lt_of_le hn1 (Nat.min_le_right _ _)
    have hn2' : n2 < N := by cases ONE_TILE_PER_CTA; exact hn2; exact lt_of_lt_of_le hn2 (Nat.min_le_right _ _)
    have hpm : i₁.toPids 0 = i₂.toPids 0 := by
      have hEq := ho1.symm.trans ho2
      by_contra hne0
      rcases Nat.lt_or_gt_of_ne hne0 with hlt | hgt
      · have : (i₁.toPids 0 + 1) * N ≤ i₂.toPids 0 * N := Nat.mul_le_mul_right N hlt
        simp only [Nat.add_mul, Nat.one_mul] at this; omega
      · have : (i₂.toPids 0 + 1) * N ≤ i₁.toPids 0 * N := Nat.mul_le_mul_right N hgt
        simp only [Nat.add_mul, Nat.one_mul] at this; omega
    exact hne (grid1_ext hpm)

/-- Per-program write footprint of `softmax_flaggems` `backward_noninner`. -/
def fgBwdNoninnerOwn (in_grad_ptr : RegionName) (N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool)
    (pid_m pid_k : Nat) : WriteFootprint :=
  fun (r, o) => r = in_grad_ptr ∧ ∃ n l,
    (if ONE_TILE_PER_CTA then n < min TILE_N N else n < N) ∧
    l < TILE_K ∧ pid_k * TILE_K + l < K ∧ o = pid_m * N * K + n * K + (pid_k * TILE_K + l)

/-- Tight per-program read domain of `softmax_flaggems` `backward_noninner`. -/
def fgBwdNoninnerRead (out_ptr out_grad_ptr : RegionName) (N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool)
    (pid_m pid_k : Nat) : RegionName × Nat → Prop :=
  fun (r, o) => (r = out_ptr ∨ r = out_grad_ptr) ∧ ∃ n l,
    (if ONE_TILE_PER_CTA then n < min TILE_N N else n < N) ∧
    l < TILE_K ∧ pid_k * TILE_K + l < K ∧ o = pid_m * N * K + n * K + (pid_k * TILE_K + l)

private def fgBwdNoninnerLoop1Body (out_ptr out_grad_ptr : RegionName) (N K TILE_N TILE_K : Nat) : List Stmt :=
  [ .assign .bool [TILE_N, TILE_K] "mask"
      (.boolAnd Broadcast.nil.consL.leadR
        (.expandDim ⟨1, by simp⟩
          (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int))))
        (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_K] "offsets_k") (.constInt (K : Int))))
  , .assign .real [TILE_N, TILE_K] "out_tile"
      (.load .real (.region out_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
        (.maskOther (.ref .bool [TILE_N, TILE_K] "mask") (.broadcast (.const 0) [TILE_N, TILE_K])))
  , .assign .real [TILE_N, TILE_K] "out_grad_tile"
      (.load .real (.region out_grad_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
        (.maskOther (.ref .bool [TILE_N, TILE_K] "mask") (.broadcast (.const 0) [TILE_N, TILE_K])))
  , .assign .real [TILE_N, TILE_K] "scale"
      (.add .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "scale")
        (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "out_tile")
          (.ref .real [TILE_N, TILE_K] "out_grad_tile")))
  , .assign .int [TILE_N] "offsets_n"
      (.add .int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.castNatToInt (.constNat TILE_N)))
  , .assign .int [TILE_N, TILE_K] "offsets"
      (.add .int Broadcast.scalarR (.ref .int [TILE_N, TILE_K] "offsets")
        (.mul .int Broadcast.nil (.constInt (TILE_N : Int)) (.constInt (K : Int)))) ]

private def fgBwdNoninnerLoop2Body (out_ptr out_grad_ptr in_grad_ptr : RegionName) (N K TILE_N TILE_K : Nat) : List Stmt :=
  [ .assign .bool [TILE_N, TILE_K] "mask"
      (.boolAnd Broadcast.nil.consL.leadR
        (.expandDim ⟨1, by simp⟩
          (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int))))
        (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_K] "offsets_k") (.constInt (K : Int))))
  , .assign .real [TILE_N, TILE_K] "out_tile"
      (.load .real (.region out_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
        (.maskOther (.ref .bool [TILE_N, TILE_K] "mask") (.broadcast (.const 0) [TILE_N, TILE_K])))
  , .assign .real [TILE_N, TILE_K] "out_grad_tile"
      (.load .real (.region out_grad_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
        (.maskOther (.ref .bool [TILE_N, TILE_K] "mask") (.broadcast (.const 0) [TILE_N, TILE_K])))
  , .assign .real [TILE_N, TILE_K] "in_grad_tile"
      (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "out_tile")
        (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "out_grad_tile")
          (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "scale"))))
  , .store .real [TILE_N, TILE_K] (.region in_grad_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
      (.ref .real [TILE_N, TILE_K] "in_grad_tile") (.mask (.ref .bool [TILE_N, TILE_K] "mask"))
  , .assign .int [TILE_N] "offsets_n"
      (.add .int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.castNatToInt (.constNat TILE_N)))
  , .assign .int [TILE_N, TILE_K] "offsets"
      (.add .int Broadcast.scalarR (.ref .int [TILE_N, TILE_K] "offsets")
        (.mul .int Broadcast.nil (.constInt (TILE_N : Int)) (.constInt (K : Int)))) ]

private theorem fg_bwd_noninner_loop1_lockstep (out_ptr out_grad_ptr : RegionName)
    (N K TILE_N TILE_K pid_m pid_k : Nat) (hTN : 0 < TILE_N) :
    let q : Nat := (N + TILE_N - 1) / TILE_N
    let kOffV : Tile .int [TILE_K] := ⟨fun j => ((pid_k * TILE_K + j.1.val : Nat) : Int)⟩
    ∀ (rem step : Nat), rem = q - step → step ≤ q →
      ∀ (s₁ s₂ : BlockState) (scV : Tile .real [TILE_N, TILE_K]),
        let nOffV : Tile .int [TILE_N] := ⟨fun j => ((step * TILE_N + j.1.val : Nat) : Int)⟩
        let offV : Tile .int [TILE_N, TILE_K] :=
          ⟨fun j => ((pid_m * N * K + (step * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val) : Nat) : Int)⟩
        s₁.AgreeOn (fun r o => fgBwdNoninnerRead out_ptr out_grad_ptr N K TILE_N TILE_K false pid_m pid_k (r, o)) s₂ →
        s₁.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
        s₁.regs .int [TILE_K] "offsets_k" = some kOffV →
        s₁.regs .int [TILE_N] "offsets_n" = some nOffV →
        s₁.regs .int [TILE_N, TILE_K] "offsets" = some offV →
        s₁.regs .real [TILE_N, TILE_K] "scale" = some scV →
        ∃ F₁ F₂ scV',
          stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgBwdNoninnerLoop1Body out_ptr out_grad_ptr N K TILE_N TILE_K) s₁ = some F₁ ∧
          stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgBwdNoninnerLoop1Body out_ptr out_grad_ptr N K TILE_N TILE_K) s₂ = some F₂ ∧
          F₁.mem = s₁.mem ∧ F₂.mem = s₂.mem ∧
          F₁.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) ∧
          F₁.regs .int [TILE_K] "offsets_k" = some kOffV ∧
          F₁.regs .real [TILE_N, TILE_K] "scale" = some scV' ∧
          F₁.AgreeOn (fun r o => fgBwdNoninnerRead out_ptr out_grad_ptr N K TILE_N TILE_K false pid_m pid_k (r, o)) F₂ := by
  intro q kOffV rem
  induction rem with
  | zero =>
    intro step hrem hle s₁ s₂ scV nOffV offV hAg hpm hk _ _ hsc
    have hGe : (N : Int) ≤ ((step * TILE_N : Nat) : Int) := by
      have h1 : N ≤ q * TILE_N := nat_le_cdiv_mul' N TILE_N hTN
      have h2 : q * TILE_N ≤ step * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      omega
    exact ⟨s₁, s₂, scV, stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe,
      stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe, rfl, rfl, hpm, hk, hsc, hAg⟩
  | succ rem ih =>
    intro step hrem hle s₁ s₂ scV nOffV offV hAg hpm hk hn ho hsc
    have hStepLt : step * TILE_N < N := by
      have hmul : (step + 1) * TILE_N ≤ q * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      have hdm : q * TILE_N ≤ N + TILE_N - 1 := by
        dsimp only [q]; rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
      simp only [Nat.add_mul, Nat.one_mul] at hmul; omega
    let u0₁ := s₁.setReg "_" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    let u0₂ := s₂.setReg "_" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg _ _ _ _
    let maskV : Tile .bool [TILE_N, TILE_K] :=
      ⟨fun j => decide (step * TILE_N + j.1.val < N) && decide (pid_k * TILE_K + j.2.1.val < K)⟩
    let offNatV : Tile .nat [TILE_N, TILE_K] :=
      ⟨fun j => pid_m * N * K + (step * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val)⟩
    let nOffV' : Tile .int [TILE_N] := ⟨fun j => (((step + 1) * TILE_N + j.1.val : Nat) : Int)⟩
    let offV' : Tile .int [TILE_N, TILE_K] :=
      ⟨fun j => ((pid_m * N * K + ((step + 1) * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val) : Nat) : Int)⟩
    let u1₁ := u0₁.setReg "mask" .bool [TILE_N, TILE_K] maskV
    let u1₂ := u0₂.setReg "mask" .bool [TILE_N, TILE_K] maskV
    have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg _ _ _ maskV
    have hMaskStep : ∀ bs : BlockState,
        bs.regs .int [TILE_N] "offsets_n" = some nOffV →
        bs.regs .int [TILE_K] "offsets_k" = some kOffV →
        stepStmt (.assign .bool [TILE_N, TILE_K] "mask"
          (.boolAnd Broadcast.nil.consL.leadR
            (.expandDim ⟨1, by simp⟩
              (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int))))
            (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_K] "offsets_k") (.constInt (K : Int))))) bs =
          some (bs.setReg "mask" .bool [TILE_N, TILE_K] maskV) := by
      intro bs hn' hk'
      have hLt : evalOp (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int))) bs =
          some ⟨fun i => decide (step * TILE_N + i.1.val < N)⟩ := by
        unfold evalOp; simp only [evalOp, hn', Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
        apply tile_ext; intro i
        simp only [nOffV, Tile.cop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt, decide_eq_decide]
        change (((step * TILE_N + i.1.val : Nat) : Int) < (N : Int)) ↔ _; omega
      have hE : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩
          (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int)))) bs =
          some (Tile.expandDim ⟨1, by simp⟩ (⟨fun i => decide (step * TILE_N + i.1.val < N)⟩ : Tile .bool [TILE_N])) := by
        unfold evalOp; rw [hLt]; rfl
      unfold stepStmt; simp only [evalOp, hE, hk', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "mask" .bool [TILE_N, TILE_K]); apply tile_ext; intro j
      simp only [maskV, kOffV, Tile.bop, Tile.expandDim, Tile.cop, Tile.scalar,
        Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt]
      congr 1
      simp only [decide_eq_decide]; change (((pid_k * TILE_K + j.2.1.val : Nat) : Int) < (K : Int)) ↔ _; omega
    have hOffNat : ∀ bs : BlockState, bs.regs .int [TILE_N, TILE_K] "offsets" = some offV →
        evalOp (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")) bs = some offNatV := by
      intro bs ho'; unfold evalOp; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro j; dsimp only [offNatV, offV]; exact Int.toNat_natCast _
    have hZero : ∀ bs : BlockState, evalOp (.broadcast (.const 0) [TILE_N, TILE_K]) bs = some ⟨fun _ => some 0⟩ := fun _ => by
      unfold evalOp; unfold evalOp; rfl
    obtain ⟨otV, hOt1, hOt2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_N, TILE_K])
      (reg := out_ptr) (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
      (m := .ref .bool [TILE_N, TILE_K] "mask") (oth := .broadcast (.const 0) [TILE_N, TILE_K]) (pad := .zero)
      (ov := offNatV) (mv := maskV) (otv := ⟨fun _ => some 0⟩)
      (hOffNat u1₁ (by simp [u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u1₂ (by rw [← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, ho]))
      (by simp [u1₁, BlockState.setReg]) (by simp [u1₂, BlockState.setReg])
      (hZero u1₁) (hZero u1₂)
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact hAg1.mem ⟨Or.inl rfl, step * TILE_N + j.1.val, j.2.1.val, ha.1, j.2.1.isLt, ha.2, rfl⟩)
    let u2₁ := u1₁.setReg "out_tile" .real [TILE_N, TILE_K] otV
    let u2₂ := u1₂.setReg "out_tile" .real [TILE_N, TILE_K] otV
    have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg _ _ _ otV
    obtain ⟨ogV, hOg1, hOg2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_N, TILE_K])
      (reg := out_grad_ptr) (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
      (m := .ref .bool [TILE_N, TILE_K] "mask") (oth := .broadcast (.const 0) [TILE_N, TILE_K]) (pad := .zero)
      (ov := offNatV) (mv := maskV) (otv := ⟨fun _ => some 0⟩)
      (hOffNat u2₁ (by simp [u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u2₂ (by rw [← hAg2.regs]; simp [u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (by simp [u2₁, u1₁, BlockState.setReg]) (by simp [u2₂, u1₂, BlockState.setReg])
      (hZero u2₁) (hZero u2₂)
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact hAg2.mem ⟨Or.inr rfl, step * TILE_N + j.1.val, j.2.1.val, ha.1, j.2.1.isLt, ha.2, rfl⟩)
    let u3₁ := u2₁.setReg "out_grad_tile" .real [TILE_N, TILE_K] ogV
    let u3₂ := u2₂.setReg "out_grad_tile" .real [TILE_N, TILE_K] ogV
    have hAg3 : u3₁.AgreeOn _ u3₂ := hAg2.setReg _ _ _ ogV
    obtain ⟨scV1, hSc1, hSc2, hAg4⟩ := stepStmt_assign_opaque_agree (d := .real) "scale"
      (.add .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "scale")
        (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "out_tile")
          (.ref .real [TILE_N, TILE_K] "out_grad_tile"))) hAg3
      (evalOp_ex_add ⟨scV, by simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hsc]⟩
        (evalOp_ex_mul ⟨otV, by simp [u3₁, u2₁, BlockState.setReg]⟩ ⟨ogV, by simp [u3₁, BlockState.setReg]⟩))
    let u4₁ := u3₁.setReg "scale" .real [TILE_N, TILE_K] scV1
    let u4₂ := u3₂.setReg "scale" .real [TILE_N, TILE_K] scV1
    let u5₁ := u4₁.setReg "offsets_n" .int [TILE_N] nOffV'
    let u5₂ := u4₂.setReg "offsets_n" .int [TILE_N] nOffV'
    let u6₁ := u5₁.setReg "offsets" .int [TILE_N, TILE_K] offV'
    let u6₂ := u5₂.setReg "offsets" .int [TILE_N, TILE_K] offV'
    have hAg6 : u6₁.AgreeOn _ u6₂ := (hAg4.setReg _ _ _ nOffV').setReg _ _ _ offV'
    have hAdvN : ∀ bs : BlockState, bs.regs .int [TILE_N] "offsets_n" = some nOffV →
        stepStmt (.assign .int [TILE_N] "offsets_n"
          (.add .int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.castNatToInt (.constNat TILE_N)))) bs =
          some (bs.setReg "offsets_n" .int [TILE_N] nOffV') := by
      intro bs hn'; unfold stepStmt; simp only [evalOp, hn', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "offsets_n" .int [TILE_N]); apply tile_ext; intro j
      simp only [nOffV', nOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, NumericDType.add,
        Int.ofNat_eq_natCast, ← Int.natCast_add]; congr 1; ring
    have hAdvO : ∀ bs : BlockState, bs.regs .int [TILE_N, TILE_K] "offsets" = some offV →
        stepStmt (.assign .int [TILE_N, TILE_K] "offsets"
          (.add .int Broadcast.scalarR (.ref .int [TILE_N, TILE_K] "offsets")
            (.mul .int Broadcast.nil (.constInt (TILE_N : Int)) (.constInt (K : Int))))) bs =
          some (bs.setReg "offsets" .int [TILE_N, TILE_K] offV') := by
      intro bs ho'; unfold stepStmt; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "offsets" .int [TILE_N, TILE_K]); apply tile_ext; intro j
      simp only [offV', offV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar,
        NumericDType.add, NumericDType.mul]
      rw [← Int.natCast_mul, ← Int.natCast_add]; congr 1; ring
    have hBody1 : stepStmts (fgBwdNoninnerLoop1Body out_ptr out_grad_ptr N K TILE_N TILE_K) u0₁ = some u6₁ := by
      dsimp only [fgBwdNoninnerLoop1Body]
      rw [stepStmts.cons_some (s' := u1₁) (hMaskStep u0₁ (by simp [u0₁, BlockState.setReg, hn]) (by simp [u0₁, BlockState.setReg, hk]))]
      rw [stepStmts.cons_some (s' := u2₁) (by unfold stepStmt; rw [hOt1]; rfl)]
      rw [stepStmts.cons_some (s' := u3₁) (by unfold stepStmt; rw [hOg1]; rfl)]
      rw [stepStmts.cons_some (s' := u4₁) hSc1]
      rw [stepStmts.cons_some (s' := u5₁) (hAdvN u4₁ (by simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u6₁) (hAdvO u5₁ (by simp [u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho])), stepStmts.nil]
    have hBody2 : stepStmts (fgBwdNoninnerLoop1Body out_ptr out_grad_ptr N K TILE_N TILE_K) u0₂ = some u6₂ := by
      dsimp only [fgBwdNoninnerLoop1Body]
      rw [stepStmts.cons_some (s' := u1₂) (hMaskStep u0₂ (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hn]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hk]))]
      rw [stepStmts.cons_some (s' := u2₂) (by unfold stepStmt; rw [hOt2]; rfl)]
      rw [stepStmts.cons_some (s' := u3₂) (by unfold stepStmt; rw [hOg2]; rfl)]
      rw [stepStmts.cons_some (s' := u4₂) hSc2]
      rw [stepStmts.cons_some (s' := u5₂) (hAdvN u4₂ (by rw [← hAg4.regs]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u6₂) (hAdvO u5₂ (by rw [← (hAg4.setReg _ _ _ nOffV').regs]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho])), stepStmts.nil]
    obtain ⟨F₁, F₂, scV', hRec1, hRec2, hMem1, hMem2, hpmF, hkF, hscF, hAgF⟩ :=
      ih (step + 1) (by omega) (by omega) u6₁ u6₂ scV1 hAg6
        (by simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hpm])
        (by simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hk])
        (by simp [u6₁, u5₁, nOffV']) (by simp [u6₁, offV'])
        (by simp [u6₁, u5₁, u4₁, BlockState.setReg])
    have hStepAdd : (((step * TILE_N : Nat) : Int) + (TILE_N : Int)) = (((step + 1) * TILE_N : Nat) : Int) := by
      simp only [Nat.add_mul, Nat.one_mul, Int.natCast_add]
    have hS1 : stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgBwdNoninnerLoop1Body out_ptr out_grad_ptr N K TILE_N TILE_K) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₁] at hBody1; rw [hBody1, hStepAdd]; exact hRec1
    have hS2 : stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgBwdNoninnerLoop1Body out_ptr out_grad_ptr N K TILE_N TILE_K) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₂] at hBody2; rw [hBody2, hStepAdd]; exact hRec2
    exact ⟨F₁, F₂, scV', hS1, hS2, hMem1, hMem2, hpmF, hkF, hscF, hAgF⟩

private theorem fg_bwd_noninner_loop2_lockstep (out_ptr out_grad_ptr in_grad_ptr : RegionName)
    (N K TILE_N TILE_K pid_m pid_k : Nat) (hTN : 0 < TILE_N)
    (scV : Tile .real [TILE_K]) :
    let q : Nat := (N + TILE_N - 1) / TILE_N
    let kOffV : Tile .int [TILE_K] := ⟨fun j => ((pid_k * TILE_K + j.1.val : Nat) : Int)⟩
    ∀ (rem step : Nat), rem = q - step → step ≤ q →
      ∀ (s₁ s₂ : BlockState),
        let nOffV : Tile .int [TILE_N] := ⟨fun j => ((step * TILE_N + j.1.val : Nat) : Int)⟩
        let offV : Tile .int [TILE_N, TILE_K] :=
          ⟨fun j => ((pid_m * N * K + (step * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val) : Nat) : Int)⟩
        s₁.AgreeOn (fun r o => fgBwdNoninnerRead out_ptr out_grad_ptr N K TILE_N TILE_K false pid_m pid_k (r, o) ∨
          (r = in_grad_ptr ∧ ∃ n l, n < step * TILE_N ∧ n < N ∧ l < TILE_K ∧ pid_k * TILE_K + l < K ∧
            o = pid_m * N * K + n * K + (pid_k * TILE_K + l))) s₂ →
        s₁.regs .int [TILE_K] "offsets_k" = some kOffV →
        s₁.regs .int [TILE_N] "offsets_n" = some nOffV →
        s₁.regs .int [TILE_N, TILE_K] "offsets" = some offV →
        s₁.regs .real [TILE_K] "scale" = some scV →
        ∃ F₁ F₂,
          stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) s₁ = some F₁ ∧
          stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) s₂ = some F₂ ∧
          BlockState.WriteWithin (fgBwdNoninnerOwn in_grad_ptr N K TILE_N TILE_K false pid_m pid_k) s₁ F₁ ∧
          BlockState.WriteWithin (fgBwdNoninnerOwn in_grad_ptr N K TILE_N TILE_K false pid_m pid_k) s₂ F₂ ∧
          F₁.AgreeOn (fun r o => fgBwdNoninnerRead out_ptr out_grad_ptr N K TILE_N TILE_K false pid_m pid_k (r, o) ∨
            fgBwdNoninnerOwn in_grad_ptr N K TILE_N TILE_K false pid_m pid_k (r, o)) F₂ := by
  intro q kOffV rem
  induction rem with
  | zero =>
    intro step hrem hle s₁ s₂ nOffV offV hAg _ _ _ _
    have hNLe : N ≤ step * TILE_N := by
      have h1 : N ≤ q * TILE_N := nat_le_cdiv_mul' N TILE_N hTN
      have h2 : q * TILE_N ≤ step * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      omega
    refine ⟨s₁, s₂, stepForRangeIntAux_ge (Nat.ne_of_gt hTN) (by omega),
      stepForRangeIntAux_ge (Nat.ne_of_gt hTN) (by omega), fun _ _ _ => rfl, fun _ _ _ => rfl,
      agreeOn_mono hAg fun r o ho => ?_⟩
    rcases ho with hRd | ⟨hr, n, l, hn, hl, hk, ho⟩
    · exact Or.inl hRd
    · exact Or.inr ⟨hr, n, l, lt_of_lt_of_le hn hNLe, hn, hl, hk, ho⟩
  | succ rem ih =>
    intro step hrem hle s₁ s₂ nOffV offV hAg hk hn ho hsc
    have hStepLt : step * TILE_N < N := by
      have hmul : (step + 1) * TILE_N ≤ q * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      have hdm : q * TILE_N ≤ N + TILE_N - 1 := by
        dsimp only [q]; rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
      simp only [Nat.add_mul, Nat.one_mul] at hmul; omega
    let u0₁ := s₁.setReg "_" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    let u0₂ := s₂.setReg "_" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg _ _ _ _
    let maskV : Tile .bool [TILE_N, TILE_K] :=
      ⟨fun j => decide (step * TILE_N + j.1.val < N) && decide (pid_k * TILE_K + j.2.1.val < K)⟩
    let offNatV : Tile .nat [TILE_N, TILE_K] :=
      ⟨fun j => pid_m * N * K + (step * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val)⟩
    let nOffV' : Tile .int [TILE_N] := ⟨fun j => (((step + 1) * TILE_N + j.1.val : Nat) : Int)⟩
    let offV' : Tile .int [TILE_N, TILE_K] :=
      ⟨fun j => ((pid_m * N * K + ((step + 1) * TILE_N + j.1.val) * K + (pid_k * TILE_K + j.2.1.val) : Nat) : Int)⟩
    let u1₁ := u0₁.setReg "mask" .bool [TILE_N, TILE_K] maskV
    let u1₂ := u0₂.setReg "mask" .bool [TILE_N, TILE_K] maskV
    have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg _ _ _ maskV
    have hMaskStep : ∀ bs : BlockState,
        bs.regs .int [TILE_N] "offsets_n" = some nOffV →
        bs.regs .int [TILE_K] "offsets_k" = some kOffV →
        stepStmt (.assign .bool [TILE_N, TILE_K] "mask"
          (.boolAnd Broadcast.nil.consL.leadR
            (.expandDim ⟨1, by simp⟩
              (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int))))
            (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_K] "offsets_k") (.constInt (K : Int))))) bs =
          some (bs.setReg "mask" .bool [TILE_N, TILE_K] maskV) := by
      intro bs hn' hk'
      have hLt : evalOp (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int))) bs =
          some ⟨fun i => decide (step * TILE_N + i.1.val < N)⟩ := by
        unfold evalOp; simp only [evalOp, hn', Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
        apply tile_ext; intro i
        simp only [nOffV, Tile.cop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt, decide_eq_decide]
        change (((step * TILE_N + i.1.val : Nat) : Int) < (N : Int)) ↔ _; omega
      have hE : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩
          (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int)))) bs =
          some (Tile.expandDim ⟨1, by simp⟩ (⟨fun i => decide (step * TILE_N + i.1.val < N)⟩ : Tile .bool [TILE_N])) := by
        unfold evalOp; rw [hLt]; rfl
      unfold stepStmt; simp only [evalOp, hE, hk', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "mask" .bool [TILE_N, TILE_K]); apply tile_ext; intro j
      simp only [maskV, kOffV, Tile.bop, Tile.expandDim, Tile.cop, Tile.scalar,
        Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt]
      congr 1
      simp only [decide_eq_decide]; change (((pid_k * TILE_K + j.2.1.val : Nat) : Int) < (K : Int)) ↔ _; omega
    have hOffNat : ∀ bs : BlockState, bs.regs .int [TILE_N, TILE_K] "offsets" = some offV →
        evalOp (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")) bs = some offNatV := by
      intro bs ho'; unfold evalOp; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro j; dsimp only [offNatV, offV]; exact Int.toNat_natCast _
    have hZero : ∀ bs : BlockState, evalOp (.broadcast (.const 0) [TILE_N, TILE_K]) bs = some ⟨fun _ => some 0⟩ := fun _ => by
      unfold evalOp; unfold evalOp; rfl
    obtain ⟨otV, hOt1, hOt2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_N, TILE_K])
      (reg := out_ptr) (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
      (m := .ref .bool [TILE_N, TILE_K] "mask") (oth := .broadcast (.const 0) [TILE_N, TILE_K]) (pad := .zero)
      (ov := offNatV) (mv := maskV) (otv := ⟨fun _ => some 0⟩)
      (hOffNat u1₁ (by simp [u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u1₂ (by rw [← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, ho]))
      (by simp [u1₁, BlockState.setReg]) (by simp [u1₂, BlockState.setReg])
      (hZero u1₁) (hZero u1₂)
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact hAg1.mem (Or.inl ⟨Or.inl rfl, step * TILE_N + j.1.val, j.2.1.val, ha.1, j.2.1.isLt, ha.2, rfl⟩))
    let u2₁ := u1₁.setReg "out_tile" .real [TILE_N, TILE_K] otV
    let u2₂ := u1₂.setReg "out_tile" .real [TILE_N, TILE_K] otV
    have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg _ _ _ otV
    obtain ⟨ogV, hOg1, hOg2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_N, TILE_K])
      (reg := out_grad_ptr) (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
      (m := .ref .bool [TILE_N, TILE_K] "mask") (oth := .broadcast (.const 0) [TILE_N, TILE_K]) (pad := .zero)
      (ov := offNatV) (mv := maskV) (otv := ⟨fun _ => some 0⟩)
      (hOffNat u2₁ (by simp [u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u2₂ (by rw [← hAg2.regs]; simp [u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (by simp [u2₁, u1₁, BlockState.setReg]) (by simp [u2₂, u1₂, BlockState.setReg])
      (hZero u2₁) (hZero u2₂)
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact hAg2.mem (Or.inl ⟨Or.inr rfl, step * TILE_N + j.1.val, j.2.1.val, ha.1, j.2.1.isLt, ha.2, rfl⟩))
    let u3₁ := u2₁.setReg "out_grad_tile" .real [TILE_N, TILE_K] ogV
    let u3₂ := u2₂.setReg "out_grad_tile" .real [TILE_N, TILE_K] ogV
    have hAg3 : u3₁.AgreeOn _ u3₂ := hAg2.setReg _ _ _ ogV
    obtain ⟨igV, hIg1, hIg2, hAg4⟩ := stepStmt_assign_opaque_agree (d := .real) "in_grad_tile"
      (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "out_tile")
        (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "out_grad_tile")
          (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "scale")))) hAg3
      (evalOp_ex_mul ⟨otV, by simp [u3₁, u2₁, BlockState.setReg]⟩
        (evalOp_ex_sub ⟨ogV, by simp [u3₁, BlockState.setReg]⟩
          (evalOp_ex_expandDim ⟨0, by simp⟩ ⟨scV, by simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hsc]⟩)))
    let u4₁ := u3₁.setReg "in_grad_tile" .real [TILE_N, TILE_K] igV
    let u4₂ := u3₂.setReg "in_grad_tile" .real [TILE_N, TILE_K] igV
    have hAg4' : u4₁.AgreeOn _ u4₂ := hAg4
    obtain ⟨u5₁, u5₂, hSt1, hSt2, hW1, hW2, hR5, hAg5⟩ := stepStmt_store_region_mask_agree_regs
      (dt := .real) (sh := [TILE_N, TILE_K]) (reg := in_grad_ptr)
      (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
      (val := .ref .real [TILE_N, TILE_K] "in_grad_tile") (m := .ref .bool [TILE_N, TILE_K] "mask")
      (ov := offNatV) (vv := igV) (mv := maskV)
      (own := fgBwdNoninnerOwn in_grad_ptr N K TILE_N TILE_K false pid_m pid_k) hAg4'
      (by simp [u4₁, BlockState.setReg]) (by simp [u4₂, BlockState.setReg])
      (by simp [u4₁, u3₁, u2₁, u1₁, BlockState.setReg]) (by simp [u4₂, u3₂, u2₂, u1₂, BlockState.setReg])
      (hOffNat u4₁ (by simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u4₂ (by rw [← hAg4'.regs]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact ⟨rfl, step * TILE_N + j.1.val, j.2.1.val, ha.1, j.2.1.isLt, ha.2, rfl⟩)
    let u6₁ := u5₁.setReg "offsets_n" .int [TILE_N] nOffV'
    let u6₂ := u5₂.setReg "offsets_n" .int [TILE_N] nOffV'
    let u7₁ := u6₁.setReg "offsets" .int [TILE_N, TILE_K] offV'
    let u7₂ := u6₂.setReg "offsets" .int [TILE_N, TILE_K] offV'
    have hAdvN : ∀ bs : BlockState, bs.regs .int [TILE_N] "offsets_n" = some nOffV →
        stepStmt (.assign .int [TILE_N] "offsets_n"
          (.add .int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.castNatToInt (.constNat TILE_N)))) bs =
          some (bs.setReg "offsets_n" .int [TILE_N] nOffV') := by
      intro bs hn'; unfold stepStmt; simp only [evalOp, hn', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "offsets_n" .int [TILE_N]); apply tile_ext; intro j
      simp only [nOffV', nOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, NumericDType.add,
        Int.ofNat_eq_natCast, ← Int.natCast_add]; congr 1; ring
    have hAdvO : ∀ bs : BlockState, bs.regs .int [TILE_N, TILE_K] "offsets" = some offV →
        stepStmt (.assign .int [TILE_N, TILE_K] "offsets"
          (.add .int Broadcast.scalarR (.ref .int [TILE_N, TILE_K] "offsets")
            (.mul .int Broadcast.nil (.constInt (TILE_N : Int)) (.constInt (K : Int))))) bs =
          some (bs.setReg "offsets" .int [TILE_N, TILE_K] offV') := by
      intro bs ho'; unfold stepStmt; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "offsets" .int [TILE_N, TILE_K]); apply tile_ext; intro j
      simp only [offV', offV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar,
        NumericDType.add, NumericDType.mul]
      rw [← Int.natCast_mul, ← Int.natCast_add]; congr 1; ring
    have hBody1 : stepStmts (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) u0₁ = some u7₁ := by
      dsimp only [fgBwdNoninnerLoop2Body]
      rw [stepStmts.cons_some (s' := u1₁) (hMaskStep u0₁ (by simp [u0₁, BlockState.setReg, hn]) (by simp [u0₁, BlockState.setReg, hk]))]
      rw [stepStmts.cons_some (s' := u2₁) (by unfold stepStmt; rw [hOt1]; rfl)]
      rw [stepStmts.cons_some (s' := u3₁) (by unfold stepStmt; rw [hOg1]; rfl)]
      rw [stepStmts.cons_some (s' := u4₁) hIg1, stepStmts.cons_some (s' := u5₁) hSt1]
      rw [stepStmts.cons_some (s' := u6₁) (hAdvN u5₁ (by rw [hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u7₁) (hAdvO u6₁ (by simp [u6₁, BlockState.setReg, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho])), stepStmts.nil]
    have hBody2 : stepStmts (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) u0₂ = some u7₂ := by
      dsimp only [fgBwdNoninnerLoop2Body]
      rw [stepStmts.cons_some (s' := u1₂) (hMaskStep u0₂ (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hn]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hk]))]
      rw [stepStmts.cons_some (s' := u2₂) (by unfold stepStmt; rw [hOt2]; rfl)]
      rw [stepStmts.cons_some (s' := u3₂) (by unfold stepStmt; rw [hOg2]; rfl)]
      rw [stepStmts.cons_some (s' := u4₂) hIg2, stepStmts.cons_some (s' := u5₂) hSt2]
      rw [stepStmts.cons_some (s' := u6₂) (hAdvN u5₂ (by rw [← hAg5.regs, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u7₂) (hAdvO u6₂ (by rw [← (hAg5.setReg _ _ _ nOffV').regs]; simp [BlockState.setReg, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho])), stepStmts.nil]
    have hAg7 : u7₁.AgreeOn (fun r o => fgBwdNoninnerRead out_ptr out_grad_ptr N K TILE_N TILE_K false pid_m pid_k (r, o) ∨
        (r = in_grad_ptr ∧ ∃ n l, n < (step + 1) * TILE_N ∧ n < N ∧ l < TILE_K ∧ pid_k * TILE_K + l < K ∧
          o = pid_m * N * K + n * K + (pid_k * TILE_K + l))) u7₂ :=
      agreeOn_mono ((hAg5.setReg _ _ _ nOffV').setReg _ _ _ offV') fun r o ho' => by
        rcases ho' with hRd | ⟨hr, n, l, hnS, hnN, hl, hk', ho'⟩
        · exact Or.inl (Or.inl hRd)
        · by_cases hlt : n < step * TILE_N
          · exact Or.inl (Or.inr ⟨hr, n, l, hlt, hnN, hl, hk', ho'⟩)
          · have hIdx : n - step * TILE_N < TILE_N := by simp only [Nat.add_mul, Nat.one_mul] at hnS; omega
            have hEqN : step * TILE_N + (n - step * TILE_N) = n := by omega
            refine Or.inr ⟨⟨⟨n - step * TILE_N, hIdx⟩, ⟨⟨l, hl⟩, PUnit.unit⟩⟩, ?_, hr, ?_⟩
            · simp [maskV, hEqN, hnN, hk']
            · simp [offNatV, hEqN, ho']
    obtain ⟨F₁, F₂, hRec1, hRec2, hRW1, hRW2, hAgF⟩ :=
      ih (step + 1) (by omega) (by omega) u7₁ u7₂ hAg7
        (by simp [u7₁, u6₁, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, hk])
        (by simp [u7₁, u6₁, nOffV']) (by simp [u7₁, offV'])
        (by simp [u7₁, u6₁, BlockState.setReg, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hsc])
    have hStepAdd : (((step * TILE_N : Nat) : Int) + (TILE_N : Int)) = (((step + 1) * TILE_N : Nat) : Int) := by
      simp only [Nat.add_mul, Nat.one_mul, Int.natCast_add]
    have hS1 : stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₁] at hBody1; rw [hBody1, hStepAdd]; exact hRec1
    have hS2 : stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₂] at hBody2; rw [hBody2, hStepAdd]; exact hRec2
    refine ⟨F₁, F₂, hS1, hS2,
      fun r o hnot => (hW1 r o hnot).trans (hRW1 r o hnot),
      fun r o hnot => (hW2 r o hnot).trans (hRW2 r o hnot), hAgF⟩

/-- Row 7 (`softmax_flaggems` backward noninner): every written cell lies in `in_grad_ptr` within `[0, M * N * K)`. -/
theorem softmax_flaggems_backward_noninner_foot_inBounds
    (in_grad_ptr : RegionName) (M N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool) (G_m G_k : Nat)
    (hGm : G_m ≤ M) (idx : GridIndex ⟨[G_m, G_k]⟩) (r : RegionName) (o : Nat)
    (ha : fgBwdNoninnerOwn in_grad_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1) (r, o)) :
    o < regionAlloc in_grad_ptr (M * N * K) r := by
  rcases ha with ⟨rfl, n, l, hn, _, hk, rfl⟩
  have hn' : n < N := by cases ONE_TILE_PER_CTA; exact hn; exact lt_of_lt_of_le hn (Nat.min_le_right _ _)
  simp only [regionAlloc, ↓reduceIte]
  exact fg_noninner_offset_inBounds hGm idx hn' hk

/-- Full structural `GridStructural` theorem for `softmax_flaggems` `backward_noninner`
(both `ONE_TILE_PER_CTA = true` and `false`). -/
theorem softmax_flaggems_backward_noninner_structural
    (out_ptr out_grad_ptr in_grad_ptr : RegionName) (M N K TILE_N TILE_K : Nat) (ONE_TILE_PER_CTA : Bool)
    (G_m G_k : Nat) (hTN : ONE_TILE_PER_CTA = false → 0 < TILE_N) (hGm : G_m ≤ M) (s : BlockState) :
    GridStructural (backward_noninner out_ptr out_grad_ptr in_grad_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA).toAlgKernel
      ⟨[G_m, G_k]⟩
      (fun idx => fgBwdNoninnerOwn in_grad_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1))
      (fun idx => fgBwdNoninnerRead out_ptr out_grad_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1))
      (regionAlloc in_grad_ptr (M * N * K)) s := by
  let kn := (backward_noninner out_ptr out_grad_ptr in_grad_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G_m, G_k]⟩),
      ProgramStructural kn
        (fgBwdNoninnerOwn in_grad_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1))
        (fgBwdNoninnerRead out_ptr out_grad_ptr N K TILE_N TILE_K ONE_TILE_PER_CTA (idx.toPids 0) (idx.toPids 1))
        (st.withGridIndex idx) := by
    intro st idx
    apply ProgramStructural.ofLockstep
    intro st₁ st₂ hAg hpids _ _ _
    let pid_m := idx.toPids 0
    let pid_k := idx.toPids 1
    have hp0 : st₁.pids 0 = pid_m := by rw [hpids]; rfl
    have hp1 : st₁.pids 1 = pid_k := by rw [hpids]; rfl
    let kOffV : Tile .int [TILE_K] := ⟨fun j => ((pid_k * TILE_K + j.1.val : Nat) : Int)⟩
    let nOff0V : Tile .int [TILE_N] := ⟨fun j => (j.1.val : Int)⟩
    let off0V : Tile .int [TILE_N, TILE_K] :=
      ⟨fun j => ((pid_m * N * K + j.1.val * K + (pid_k * TILE_K + j.2.1.val) : Nat) : Int)⟩
    let off0NatV : Tile .nat [TILE_N, TILE_K] :=
      ⟨fun j => pid_m * N * K + j.1.val * K + (pid_k * TILE_K + j.2.1.val)⟩
    let mkPre (bs : BlockState) : BlockState :=
      ((bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))).setReg
        "pid_k" .int [] (Tile.scalar (pid_k : Int))).setReg "offsets_k" .int [TILE_K] kOffV
    have hPre : ∀ bs : BlockState, bs.pids 0 = pid_m → bs.pids 1 = pid_k →
        stepStmts (kn.body.take 3) bs = some (mkPre bs) := by
      intro bs h0 h1
      dsimp only [kn, backward_noninner, backward_noninner_kernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take, mkPre]
      let p1 := bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))
      let p2 := p1.setReg "pid_k" .int [] (Tile.scalar (pid_k : Int))
      let p3 := p2.setReg "offsets_k" .int [TILE_K] kOffV
      rw [stepStmts.cons_some (s' := p1) (by simp [stepStmt, evalOp, p1, h0])]
      rw [stepStmts.cons_some (s' := p2) (by simp [stepStmt, evalOp, p2, p1, BlockState.setReg, h1])]
      rw [stepStmts.cons_some (s' := p3) (by
        have hpk2 : p2.regs .int [] "pid_k" = some (Tile.scalar (pid_k : Int)) := by simp [p2, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hpk2, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p2.setReg "offsets_k" .int [TILE_K]); apply tile_ext; intro j
        simp only [kOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add]), stepStmts.nil]
    have hSetNO : ∀ bs : BlockState, bs.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
        bs.regs .int [TILE_K] "offsets_k" = some kOffV →
        stepStmts
          [ .assign .int [TILE_N] "offsets_n" (.castNatToInt (.arange TILE_N))
          , .assign .int [TILE_N, TILE_K] "offsets"
              (.add .int Broadcast.nil.consL.leadR
                (.add .int Broadcast.scalarL
                  (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
                  (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "offsets_n")) (.constInt (K : Int))))
                (.ref .int [TILE_K] "offsets_k")) ] bs =
          some ((bs.setReg "offsets_n" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_N, TILE_K] off0V) := by
      intro bs hpm hk
      let q1 := bs.setReg "offsets_n" .int [TILE_N] nOff0V
      rw [stepStmts.cons_some (s' := q1) (by unfold stepStmt; simp [evalOp, q1, nOff0V])]
      rw [stepStmts.cons_some (s' := q1.setReg "offsets" .int [TILE_N, TILE_K] off0V) (by
        have hE : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩ (.ref .int [TILE_N] "offsets_n")) q1 =
            some (Tile.expandDim ⟨1, by simp⟩ nOff0V) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ q1 (by simp [q1])
        have hpm1 : q1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by simp [q1, hpm]
        have hk1 : q1.regs .int [TILE_K] "offsets_k" = some kOffV := by simp [q1, hk]
        unfold stepStmt; simp only [evalOp, hE, hpm1, hk1, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (q1.setReg "offsets" .int [TILE_N, TILE_K]); apply tile_ext; intro j; rcases j with ⟨j0, j1, ⟨⟩⟩
        simp only [off0V, nOff0V, kOffV, Tile.bop, Tile.expandDim, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
          NumericDType.add, NumericDType.mul, TileShape.dropInsertedIndex]
        rw [← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add]), stepStmts.nil]
    let p3₁ := mkPre st₁; let p3₂ := mkPre st₂
    have hAg3 : p3₁.AgreeOn _ p3₂ := ((hAg.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    rcases (by cases ONE_TILE_PER_CTA <;> simp : ONE_TILE_PER_CTA = true ∨ ONE_TILE_PER_CTA = false) with rfl | rfl
    ·
      let mask0V : Tile .bool [TILE_N, TILE_K] :=
        ⟨fun j => decide (j.1.val < N) && decide (pid_k * TILE_K + j.2.1.val < K)⟩
      let t2₁ := (p3₁.setReg "offsets_n" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_N, TILE_K] off0V
      let t2₂ := (p3₂.setReg "offsets_n" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_N, TILE_K] off0V
      let t3₁ := t2₁.setReg "mask" .bool [TILE_N, TILE_K] mask0V
      let t3₂ := t2₂.setReg "mask" .bool [TILE_N, TILE_K] mask0V
      have hAgT3 : t3₁.AgreeOn _ t3₂ := ((hAg3.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      have hMaskStep : ∀ bs : BlockState, bs.regs .int [TILE_N] "offsets_n" = some nOff0V →
          bs.regs .int [TILE_K] "offsets_k" = some kOffV →
          stepStmt (.assign .bool [TILE_N, TILE_K] "mask"
            (.boolAnd Broadcast.nil.consL.leadR
              (.expandDim ⟨1, by simp⟩
                (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int))))
              (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_K] "offsets_k") (.constInt (K : Int))))) bs =
            some (bs.setReg "mask" .bool [TILE_N, TILE_K] mask0V) := by
        intro bs hn' hk'
        have hLt : evalOp (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int))) bs =
            some ⟨fun i => decide (i.1.val < N)⟩ := by
          unfold evalOp; simp only [evalOp, hn', Bind.bind, Option.bind, Pure.pure, Option.some.injEq]
          apply tile_ext; intro i
          simp only [nOff0V, Tile.cop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt, decide_eq_decide]
          change ((i.1.val : Int) < (N : Int)) ↔ _; omega
        have hE : evalOp (shape := [TILE_N, 1]) (.expandDim (shape := [TILE_N]) ⟨1, by simp⟩
            (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int)))) bs =
            some (Tile.expandDim ⟨1, by simp⟩ (⟨fun i => decide (i.1.val < N)⟩ : Tile .bool [TILE_N])) := by
          unfold evalOp; rw [hLt]; rfl
        unfold stepStmt; simp only [evalOp, hE, hk', Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (bs.setReg "mask" .bool [TILE_N, TILE_K]); apply tile_ext; intro j
        simp only [mask0V, kOffV, Tile.bop, Tile.expandDim, Tile.cop, Tile.scalar,
          Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt]
        congr 1
        simp only [decide_eq_decide]; change (((pid_k * TILE_K + j.2.1.val : Nat) : Int) < (K : Int)) ↔ _; omega
      have hOffNat : ∀ bs : BlockState, bs.regs .int [TILE_N, TILE_K] "offsets" = some off0V →
          evalOp (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")) bs = some off0NatV := by
        intro bs ho'; unfold evalOp; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
        apply tile_ext; intro j; dsimp only [off0NatV, off0V]; exact Int.toNat_natCast _
      have hZero : ∀ bs : BlockState, evalOp (.broadcast (.const 0) [TILE_N, TILE_K]) bs = some ⟨fun _ => some 0⟩ := fun _ => by
        unfold evalOp; unfold evalOp; rfl
      obtain ⟨otV, hOt1, hOt2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_N, TILE_K])
        (reg := out_ptr) (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
        (m := .ref .bool [TILE_N, TILE_K] "mask") (oth := .broadcast (.const 0) [TILE_N, TILE_K]) (pad := .zero)
        (ov := off0NatV) (mv := mask0V) (otv := ⟨fun _ => some 0⟩)
        (hOffNat t3₁ (by simp [t3₁, t2₁, BlockState.setReg])) (hOffNat t3₂ (by simp [t3₂, t2₂, BlockState.setReg]))
        (by simp [t3₁, BlockState.setReg]) (by simp [t3₂, BlockState.setReg])
        (hZero t3₁) (hZero t3₂)
        (fun j ha => by
          simp only [mask0V, Bool.and_eq_true, decide_eq_true_eq] at ha
          exact hAgT3.mem ⟨Or.inl rfl, j.1.val, j.2.1.val, lt_min j.1.isLt ha.1, j.2.1.isLt, ha.2, rfl⟩)
      let t4₁ := t3₁.setReg "out_tile" .real [TILE_N, TILE_K] otV
      let t4₂ := t3₂.setReg "out_tile" .real [TILE_N, TILE_K] otV
      have hAgT4 : t4₁.AgreeOn _ t4₂ := hAgT3.setReg _ _ _ otV
      obtain ⟨ogV, hOg1, hOg2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_N, TILE_K])
        (reg := out_grad_ptr) (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
        (m := .ref .bool [TILE_N, TILE_K] "mask") (oth := .broadcast (.const 0) [TILE_N, TILE_K]) (pad := .zero)
        (ov := off0NatV) (mv := mask0V) (otv := ⟨fun _ => some 0⟩)
        (hOffNat t4₁ (by simp [t4₁, t3₁, t2₁, BlockState.setReg])) (hOffNat t4₂ (by simp [t4₂, t3₂, t2₂, BlockState.setReg]))
        (by simp [t4₁, t3₁, BlockState.setReg]) (by simp [t4₂, t3₂, BlockState.setReg])
        (hZero t4₁) (hZero t4₂)
        (fun j ha => by
          simp only [mask0V, Bool.and_eq_true, decide_eq_true_eq] at ha
          exact hAgT4.mem ⟨Or.inr rfl, j.1.val, j.2.1.val, lt_min j.1.isLt ha.1, j.2.1.isLt, ha.2, rfl⟩)
      let t5₁ := t4₁.setReg "out_grad_tile" .real [TILE_N, TILE_K] ogV
      let t5₂ := t4₂.setReg "out_grad_tile" .real [TILE_N, TILE_K] ogV
      have hAgT5 : t5₁.AgreeOn _ t5₂ := hAgT4.setReg _ _ _ ogV
      obtain ⟨scV, hSc1, hSc2, hAgT6⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := [TILE_K]) "scale"
        (.reduceSum ⟨0, by simp⟩ false
          (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "out_tile")
            (.ref .real [TILE_N, TILE_K] "out_grad_tile"))) hAgT5
        (evalOp_ex_reduceSum (sh := [TILE_N, TILE_K]) ⟨0, by simp⟩ false (evalOp_ex_mul ⟨otV, by simp [t5₁, t4₁, BlockState.setReg]⟩ ⟨ogV, by simp [t5₁, BlockState.setReg]⟩))
      let t6₁ := t5₁.setReg "scale" .real [TILE_K] scV; let t6₂ := t5₂.setReg "scale" .real [TILE_K] scV
      have hAgT6' : t6₁.AgreeOn _ t6₂ := hAgT6
      obtain ⟨igV, hIg1, hIg2, hAgT7⟩ := stepStmt_assign_opaque_agree (d := .real) "in_grad_tile"
        (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "out_tile")
          (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "out_grad_tile")
            (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "scale")))) hAgT6'
        (evalOp_ex_mul ⟨otV, by simp [t6₁, t5₁, t4₁, BlockState.setReg]⟩
          (evalOp_ex_sub ⟨ogV, by simp [t6₁, t5₁, BlockState.setReg]⟩
            (evalOp_ex_expandDim ⟨0, by simp⟩ ⟨scV, by simp [t6₁, BlockState.setReg]⟩)))
      let t7₁ := t6₁.setReg "in_grad_tile" .real [TILE_N, TILE_K] igV
      let t7₂ := t6₂.setReg "in_grad_tile" .real [TILE_N, TILE_K] igV
      have hAgT7' : t7₁.AgreeOn _ t7₂ := hAgT7
      obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, _, hAgF⟩ := stepStmt_store_region_mask_agree_regs
        (dt := .real) (sh := [TILE_N, TILE_K]) (reg := in_grad_ptr)
        (off := .castIntToNat (.ref .int [TILE_N, TILE_K] "offsets"))
        (val := .ref .real [TILE_N, TILE_K] "in_grad_tile") (m := .ref .bool [TILE_N, TILE_K] "mask")
        (ov := off0NatV) (vv := igV) (mv := mask0V)
        (own := fgBwdNoninnerOwn in_grad_ptr N K TILE_N TILE_K true pid_m pid_k) hAgT7'
        (by simp [t7₁, BlockState.setReg]) (by simp [t7₂, BlockState.setReg])
        (by simp [t7₁, t6₁, t5₁, t4₁, t3₁, BlockState.setReg]) (by simp [t7₂, t6₂, t5₂, t4₂, t3₂, BlockState.setReg])
        (hOffNat t7₁ (by simp [t7₁, t6₁, t5₁, t4₁, t3₁, t2₁, BlockState.setReg]))
        (hOffNat t7₂ (by simp [t7₂, t6₂, t5₂, t4₂, t3₂, t2₂, BlockState.setReg]))
        (fun j ha => by
          simp only [mask0V, Bool.and_eq_true, decide_eq_true_eq] at ha
          exact ⟨rfl, j.1.val, j.2.1.val, lt_min j.1.isLt ha.1, j.2.1.isLt, ha.2, rfl⟩)
      let tBranch : List Stmt :=
        [ .assign .int [TILE_N] "offsets_n" (.castNatToInt (.arange TILE_N))
        , .assign .int [TILE_N, TILE_K] "offsets"
            (.add .int Broadcast.nil.consL.leadR
              (.add .int Broadcast.scalarL
                (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
                (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "offsets_n")) (.constInt (K : Int))))
              (.ref .int [TILE_K] "offsets_k"))
        , .assign .bool [TILE_N, TILE_K] "mask"
            (.boolAnd Broadcast.nil.consL.leadR
              (.expandDim ⟨1, by simp⟩
                (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "offsets_n") (.constInt (N : Int))))
              (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_K] "offsets_k") (.constInt (K : Int))))
        , .assign .real [TILE_N, TILE_K] "out_tile"
            (.load .real (.region out_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
              (.maskOther (.ref .bool [TILE_N, TILE_K] "mask") (.broadcast (.const 0) [TILE_N, TILE_K])))
        , .assign .real [TILE_N, TILE_K] "out_grad_tile"
            (.load .real (.region out_grad_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
              (.maskOther (.ref .bool [TILE_N, TILE_K] "mask") (.broadcast (.const 0) [TILE_N, TILE_K])))
        , .assign .real [TILE_K] "scale"
            (.reduceSum ⟨0, by simp⟩ false
              (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "out_tile")
                (.ref .real [TILE_N, TILE_K] "out_grad_tile")))
        , .assign .real [TILE_N, TILE_K] "in_grad_tile"
            (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_N, TILE_K] "out_tile")
              (.sub .real Broadcast.nil.consSame.consR (.ref .real [TILE_N, TILE_K] "out_grad_tile")
                (.expandDim ⟨0, by simp⟩ (.ref .real [TILE_K] "scale"))))
        , .store .real [TILE_N, TILE_K] (.region in_grad_ptr (.castIntToNat (.ref .int [TILE_N, TILE_K] "offsets")))
            (.ref .real [TILE_N, TILE_K] "in_grad_tile") (.mask (.ref .bool [TILE_N, TILE_K] "mask")) ]
      have hTB1 : stepStmts tBranch p3₁ = some F₁ := by
        rw [← List.take_append_drop 2 tBranch]; dsimp only [tBranch, List.take, List.drop]
        rw [stepStmts.append_some (s' := t2₁) (hSetNO p3₁ (by simp [p3₁, mkPre]) (by simp [p3₁, mkPre]))]
        rw [stepStmts.cons_some (s' := t3₁) (hMaskStep t2₁ (by simp [t2₁]) (by simp [t2₁, p3₁, mkPre]))]
        rw [stepStmts.cons_some (s' := t4₁) (by unfold stepStmt; rw [hOt1]; rfl)]
        rw [stepStmts.cons_some (s' := t5₁) (by unfold stepStmt; rw [hOg1]; rfl)]
        rw [stepStmts.cons_some (s' := t6₁) hSc1, stepStmts.cons_some (s' := t7₁) hIg1]
        rw [stepStmts.cons_some (s' := F₁) hSt1, stepStmts.nil]
      have hTB2 : stepStmts tBranch p3₂ = some F₂ := by
        rw [← List.take_append_drop 2 tBranch]; dsimp only [tBranch, List.take, List.drop]
        rw [stepStmts.append_some (s' := t2₂) (hSetNO p3₂ (by simp [p3₂, mkPre]) (by simp [p3₂, mkPre]))]
        rw [stepStmts.cons_some (s' := t3₂) (hMaskStep t2₂ (by simp [t2₂]) (by simp [t2₂, p3₂, mkPre]))]
        rw [stepStmts.cons_some (s' := t4₂) (by unfold stepStmt; rw [hOt2]; rfl)]
        rw [stepStmts.cons_some (s' := t5₂) (by unfold stepStmt; rw [hOg2]; rfl)]
        rw [stepStmts.cons_some (s' := t6₂) hSc2, stepStmts.cons_some (s' := t7₂) hIg2]
        rw [stepStmts.cons_some (s' := F₂) hSt2, stepStmts.nil]
      have hStitch : ∀ bs F, bs.pids 0 = pid_m → bs.pids 1 = pid_k → stepStmts tBranch (mkPre bs) = some F →
          exec kn bs = some F := by
        intro bs F h0 h1 htb
        change stepStmts kn.body bs = some F
        rw [← List.take_append_drop 3 kn.body, stepStmts.append_some (hPre bs h0 h1)]
        obtain ⟨eb, hD⟩ : ∃ eb, kn.body.drop 3 = [.ifThenElse (.constBool true) tBranch eb] := ⟨_, rfl⟩
        rw [hD, stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp])]; exact htb), stepStmts.nil]
      refine ⟨F₁, F₂, hStitch st₁ F₁ hp0 hp1 hTB1,
        hStitch st₂ F₂ (by rw [← hAg.pids]; exact hp0) (by rw [← hAg.pids]; exact hp1) hTB2,
        hW1, hW2, agreeOn_mono hAgF fun r o ho => ?_⟩
      rcases ho with ⟨hr, n, l, hn, hl, hk, ho⟩
      exact Or.inr ⟨⟨⟨n, lt_of_lt_of_le hn (Nat.min_le_left _ _)⟩, ⟨⟨l, hl⟩, PUnit.unit⟩⟩,
        by simpa [mask0V, pid_k] using And.intro (lt_of_lt_of_le hn (Nat.min_le_right _ _)) hk, hr, ho⟩
    ·
      have hTNPos : 0 < TILE_N := hTN rfl
      let q : Nat := (N + TILE_N - 1) / TILE_N
      let sc0V : Tile .real [TILE_N, TILE_K] := ⟨fun _ => some 0⟩
      let e2₁ := (p3₁.setReg "offsets_n" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_N, TILE_K] off0V
      let e2₂ := (p3₂.setReg "offsets_n" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_N, TILE_K] off0V
      let e3₁ := e2₁.setReg "scale" .real [TILE_N, TILE_K] sc0V
      let e3₂ := e2₂.setReg "scale" .real [TILE_N, TILE_K] sc0V
      have hAgE3 : e3₁.AgreeOn _ e3₂ := ((hAg3.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨e4₁, e4₂, sc1V, hL1_1, hL1_2, hMem1, hMem2, hpm4, hk4, hsc4, hAgE4⟩ :=
        fg_bwd_noninner_loop1_lockstep out_ptr out_grad_ptr N K TILE_N TILE_K pid_m pid_k hTNPos q 0 (Nat.sub_zero _).symm (Nat.zero_le _)
          e3₁ e3₂ sc0V hAgE3
          (by simp [e3₁, e2₁, p3₁, mkPre]) (by simp [e3₁, e2₁, p3₁, mkPre, kOffV])
          (by simpa [nOff0V] using (by simp [e3₁, e2₁] : e3₁.regs .int [TILE_N] "offsets_n" = some nOff0V))
          (by simpa [off0V] using (by simp [e3₁, e2₁] : e3₁.regs .int [TILE_N, TILE_K] "offsets" = some off0V))
          (by simp [e3₁])
      obtain ⟨scRedV, hSR1, hSR2, hAgE5⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := [TILE_K]) "scale"
        (.reduceSum ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "scale")) hAgE4
        (evalOp_ex_reduceSum (sh := [TILE_N, TILE_K]) ⟨0, by simp⟩ false ⟨sc1V, by simp [hsc4]⟩)
      let e5₁ := e4₁.setReg "scale" .real [TILE_K] scRedV
      let e5₂ := e4₂.setReg "scale" .real [TILE_K] scRedV
      let e7₁ := (e5₁.setReg "offsets_n" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_N, TILE_K] off0V
      let e7₂ := (e5₂.setReg "offsets_n" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_N, TILE_K] off0V
      have hAgE7 : e7₁.AgreeOn (fun r o => fgBwdNoninnerRead out_ptr out_grad_ptr N K TILE_N TILE_K false pid_m pid_k (r, o) ∨
          (r = in_grad_ptr ∧ ∃ n l, n < 0 * TILE_N ∧ n < N ∧ l < TILE_K ∧ pid_k * TILE_K + l < K ∧
            o = pid_m * N * K + n * K + (pid_k * TILE_K + l))) e7₂ :=
        agreeOn_mono ((hAgE5.setReg _ _ _ nOff0V).setReg _ _ _ off0V) fun _ _ ho => by
          rcases ho with hRd | ⟨_, n, _, hn0, _⟩
          · exact hRd
          · omega
      obtain ⟨F₁, F₂, hL2_1, hL2_2, hW1, hW2, hAgF⟩ :=
        fg_bwd_noninner_loop2_lockstep out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K pid_m pid_k hTNPos scRedV
          q 0 (Nat.sub_zero _).symm (Nat.zero_le _) e7₁ e7₂ hAgE7
          (by simp [e7₁, e5₁, hk4])
          (by simpa [nOff0V] using (by simp [e7₁] : e7₁.regs .int [TILE_N] "offsets_n" = some nOff0V))
          (by simpa [off0V] using (by simp [e7₁] : e7₁.regs .int [TILE_N, TILE_K] "offsets" = some off0V))
          (by simp [e7₁, e5₁])
      let eBranch : List Stmt :=
        [ .assign .int [TILE_N] "offsets_n" (.castNatToInt (.arange TILE_N))
        , .assign .int [TILE_N, TILE_K] "offsets"
            (.add .int Broadcast.nil.consL.leadR
              (.add .int Broadcast.scalarL
                (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
                (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "offsets_n")) (.constInt (K : Int))))
              (.ref .int [TILE_K] "offsets_k"))
        , .assign .real [TILE_N, TILE_K] "scale" (.full [TILE_N, TILE_K] (.const 0))
        , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
            (fgBwdNoninnerLoop1Body out_ptr out_grad_ptr N K TILE_N TILE_K)
        , .assign .real [TILE_K] "scale" (.reduceSum ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "scale"))
        , .assign .int [TILE_N] "offsets_n" (.castNatToInt (.arange TILE_N))
        , .assign .int [TILE_N, TILE_K] "offsets"
            (.add .int Broadcast.nil.consL.leadR
              (.add .int Broadcast.scalarL
                (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
                (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "offsets_n")) (.constInt (K : Int))))
              (.ref .int [TILE_K] "offsets_k"))
        , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
            (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) ]
      have hEB : ∀ p3 e2 e3 e4 e5 e7 F,
          p3.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          p3.regs .int [TILE_K] "offsets_k" = some kOffV →
          e2 = (p3.setReg "offsets_n" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_N, TILE_K] off0V →
          e3 = e2.setReg "scale" .real [TILE_N, TILE_K] sc0V →
          stepForRangeIntAux "_" 0 (N : Int) TILE_N (fgBwdNoninnerLoop1Body out_ptr out_grad_ptr N K TILE_N TILE_K) e3 = some e4 →
          stepStmt (.assign .real [TILE_K] "scale" (.reduceSum ⟨0, by simp⟩ false (.ref .real [TILE_N, TILE_K] "scale"))) e4 = some e5 →
          e5.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) →
          e5.regs .int [TILE_K] "offsets_k" = some kOffV →
          e7 = (e5.setReg "offsets_n" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_N, TILE_K] off0V →
          stepForRangeIntAux "_" 0 (N : Int) TILE_N (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) e7 = some F →
          stepStmts eBranch p3 = some F := by
        intro p3 e2 e3 e4 e5 e7 F hpm3 hk3 he2 he3 hl1 hsr hpm5 hk5 he7 hl2
        rw [← List.take_append_drop 2 eBranch]; dsimp only [eBranch, List.take, List.drop]
        rw [stepStmts.append_some (s' := e2) (by rw [he2]; exact hSetNO p3 hpm3 hk3)]
        rw [stepStmts.cons_some (s' := e3) (by rw [he3]; unfold stepStmt; unfold evalOp; simp [sc0V])]
        rw [stepStmts.cons_some (s' := e4) (by
          rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (N : Int)) (stepV := TILE_N)
            (by simp) (by simp) (by simp)]; exact hl1)]
        rw [stepStmts.cons_some (s' := e5) hsr]
        have hTail : stepStmts
            [ .assign .int [TILE_N] "offsets_n" (.castNatToInt (.arange TILE_N))
            , .assign .int [TILE_N, TILE_K] "offsets"
                (.add .int Broadcast.nil.consL.leadR
                  (.add .int Broadcast.scalarL
                    (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
                    (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "offsets_n")) (.constInt (K : Int))))
                  (.ref .int [TILE_K] "offsets_k"))
            , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
                (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) ] e5 = some F := by
          rw [show ([ .assign .int [TILE_N] "offsets_n" (.castNatToInt (.arange TILE_N))
            , .assign .int [TILE_N, TILE_K] "offsets"
                (.add .int Broadcast.nil.consL.leadR
                  (.add .int Broadcast.scalarL
                    (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
                    (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "offsets_n")) (.constInt (K : Int))))
                  (.ref .int [TILE_K] "offsets_k"))
            , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
                (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) ] : List Stmt) =
              [ .assign .int [TILE_N] "offsets_n" (.castNatToInt (.arange TILE_N))
              , .assign .int [TILE_N, TILE_K] "offsets"
                  (.add .int Broadcast.nil.consL.leadR
                    (.add .int Broadcast.scalarL
                      (.mul .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "pid_m") (.constInt (N : Int))) (.constInt (K : Int)))
                      (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_N] "offsets_n")) (.constInt (K : Int))))
                    (.ref .int [TILE_K] "offsets_k")) ] ++
              [ .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
                  (fgBwdNoninnerLoop2Body out_ptr out_grad_ptr in_grad_ptr N K TILE_N TILE_K) ] from rfl]
          rw [stepStmts.append_some (s' := e7) (by rw [he7]; exact hSetNO e5 hpm5 hk5)]
          rw [stepStmts.cons_some (by
            rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (N : Int)) (stepV := TILE_N)
              (by simp) (by simp) (by simp)]; exact hl2), stepStmts.nil]
        exact hTail
      have hEB1 := hEB p3₁ e2₁ e3₁ e4₁ e5₁ e7₁ F₁
        (by simp [p3₁, mkPre]) (by simp [p3₁, mkPre]) rfl rfl
        (by simpa using hL1_1) hSR1 (by simp [e5₁, hpm4]) (by simp [e5₁, hk4, kOffV])
        rfl (by simpa using hL2_1)
      have hEB2 := hEB p3₂ e2₂ e3₂ e4₂ e5₂ e7₂ F₂
        (by simp [p3₂, mkPre]) (by simp [p3₂, mkPre]) rfl rfl
        (by simpa using hL1_2) hSR2 (by rw [show e5₂.regs = e5₁.regs from hAgE5.regs.symm]; simp [e5₁, hpm4])
        (by rw [show e5₂.regs = e5₁.regs from hAgE5.regs.symm]; simp [e5₁, hk4, kOffV]) rfl (by simpa using hL2_2)
      have hStitch : ∀ bs F, bs.pids 0 = pid_m → bs.pids 1 = pid_k → stepStmts eBranch (mkPre bs) = some F →
          exec kn bs = some F := by
        intro bs F h0 h1 heb
        change stepStmts kn.body bs = some F
        rw [← List.take_append_drop 3 kn.body, stepStmts.append_some (hPre bs h0 h1)]
        obtain ⟨tb, hD⟩ : ∃ tb, kn.body.drop 3 = [.ifThenElse (.constBool false) tb eBranch] := ⟨_, rfl⟩
        rw [hD, stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp])]; exact heb), stepStmts.nil]
      refine ⟨F₁, F₂, hStitch st₁ F₁ hp0 hp1 hEB1,
        hStitch st₂ F₂ (by rw [← hAg.pids]; exact hp0) (by rw [← hAg.pids]; exact hp1) hEB2,
        fun r o hnot => ?_, fun r o hnot => ?_, agreeOn_mono hAgF fun _ _ ho => Or.inr ho⟩
      · have : e7₁.mem = st₁.mem := by simp only [e7₁, e5₁, BlockState.setReg, hMem1, e3₁, e2₁, p3₁, mkPre]
        rw [← this]; exact hW1 r o hnot
      · have : e7₂.mem = st₂.mem := by simp only [e7₂, e5₂, BlockState.setReg, hMem2, e3₂, e2₂, p3₂, mkPre]
        rw [← this]; exact hW2 r o hnot
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (softmax_flaggems_backward_noninner_foot_inBounds in_grad_ptr M N K TILE_N TILE_K ONE_TILE_PER_CTA G_m G_k hGm)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, n1, l1, hn1, hl1, hk1, ho1⟩
    rcases h₂ with ⟨_, n2, l2, hn2, hl2, hk2, ho2⟩
    have hn1' : n1 < N := by cases ONE_TILE_PER_CTA; exact hn1; exact lt_of_lt_of_le hn1 (Nat.min_le_right _ _)
    have hn2' : n2 < N := by cases ONE_TILE_PER_CTA; exact hn2; exact lt_of_lt_of_le hn2 (Nat.min_le_right _ _)
    have ⟨hpm, hpk⟩ := fg_noninner_addr_injective hn1' hn2' hl1 hl2 hk1 hk2 (ho1.symm.trans ho2)
    exact hne (grid2_ext hpm hpk)

/-- Per-program write footprint of `softmax_flaggems` `backward_inner`. -/
def fgBwdInnerOwn (in_grad_ptr : RegionName) (M N TILE_M TILE_N : Nat) (ONE_TILE_PER_CTA : Bool)
    (pid_m : Nat) : WriteFootprint :=
  fun (r, o) => r = in_grad_ptr ∧ ∃ i n,
    i < TILE_M ∧ pid_m * TILE_M + i < M ∧
    (if ONE_TILE_PER_CTA then n < min TILE_N N else n < N) ∧
    o = (pid_m * TILE_M + i) * N + n

/-- Tight per-program read domain of `softmax_flaggems` `backward_inner`. -/
def fgBwdInnerRead (out_ptr out_grad_ptr : RegionName) (M N TILE_M TILE_N : Nat) (ONE_TILE_PER_CTA : Bool)
    (pid_m : Nat) : RegionName × Nat → Prop :=
  fun (r, o) => (r = out_ptr ∨ r = out_grad_ptr) ∧ ∃ i n,
    i < TILE_M ∧ pid_m * TILE_M + i < M ∧
    (if ONE_TILE_PER_CTA then n < min TILE_N N else n < N) ∧
    o = (pid_m * TILE_M + i) * N + n

private def fgBwdInnerLoop1Body (out_ptr out_grad_ptr : RegionName) (M N TILE_M TILE_N : Nat) : List Stmt :=
  [ .assign .bool [TILE_M, TILE_N] "mask"
      (.boolAnd Broadcast.nil.consL.leadR
        (.lt ComparableDType.int Broadcast.scalarR
          (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (M : Int)))
        (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.constInt (N : Int))))
  , .assign .real [TILE_M, TILE_N] "out_tile"
      (.load .real (.region out_ptr (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")))
        (.maskOther (.ref .bool [TILE_M, TILE_N] "mask") (.broadcast (.const 0) [TILE_M, TILE_N])))
  , .assign .real [TILE_M, TILE_N] "out_grad_tile"
      (.load .real (.region out_grad_ptr (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")))
        (.maskOther (.ref .bool [TILE_M, TILE_N] "mask") (.broadcast (.const 0) [TILE_M, TILE_N])))
  , .assign .real [TILE_M, TILE_N] "scale"
      (.add .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "scale")
        (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "out_tile")
          (.ref .real [TILE_M, TILE_N] "out_grad_tile")))
  , .assign .int [TILE_N] "n_offsets"
      (.add .int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.castNatToInt (.constNat TILE_N)))
  , .assign .int [TILE_M, TILE_N] "offsets"
      (.add .int Broadcast.scalarR (.ref .int [TILE_M, TILE_N] "offsets") (.castNatToInt (.constNat TILE_N))) ]

private def fgBwdInnerLoop2Body (out_ptr out_grad_ptr in_grad_ptr : RegionName) (M N TILE_M TILE_N : Nat) : List Stmt :=
  [ .assign .bool [TILE_M, TILE_N] "mask"
      (.boolAnd Broadcast.nil.consL.leadR
        (.lt ComparableDType.int Broadcast.scalarR
          (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (M : Int)))
        (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.constInt (N : Int))))
  , .assign .real [TILE_M, TILE_N] "out_tile"
      (.load .real (.region out_ptr (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")))
        (.maskOther (.ref .bool [TILE_M, TILE_N] "mask") (.broadcast (.const 0) [TILE_M, TILE_N])))
  , .assign .real [TILE_M, TILE_N] "out_grad_tile"
      (.load .real (.region out_grad_ptr (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")))
        (.maskOther (.ref .bool [TILE_M, TILE_N] "mask") (.broadcast (.const 0) [TILE_M, TILE_N])))
  , .assign .real [TILE_M, TILE_N] "in_grad_tile"
      (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "out_tile")
        (.sub .real Broadcast.nil.consR.consSame (.ref .real [TILE_M, TILE_N] "out_grad_tile")
          (.expandDim ⟨1, by simp⟩ (.ref .real [TILE_M] "scale"))))
  , .store .real [TILE_M, TILE_N] (.region in_grad_ptr (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")))
      (.ref .real [TILE_M, TILE_N] "in_grad_tile") (.mask (.ref .bool [TILE_M, TILE_N] "mask"))
  , .assign .int [TILE_N] "n_offsets"
      (.add .int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.castNatToInt (.constNat TILE_N)))
  , .assign .int [TILE_M, TILE_N] "offsets"
      (.add .int Broadcast.scalarR (.ref .int [TILE_M, TILE_N] "offsets") (.castNatToInt (.constNat TILE_N))) ]

private theorem fg_bwd_inner_loop1_lockstep (out_ptr out_grad_ptr : RegionName)
    (M N TILE_M TILE_N pid_m : Nat) (hTN : 0 < TILE_N) :
    let q : Nat := (N + TILE_N - 1) / TILE_N
    let mOffV : Tile .int [TILE_M] := ⟨fun j => ((pid_m * TILE_M + j.1.val : Nat) : Int)⟩
    ∀ (rem step : Nat), rem = q - step → step ≤ q →
      ∀ (s₁ s₂ : BlockState) (scV : Tile .real [TILE_M, TILE_N]),
        let nOffV : Tile .int [TILE_N] := ⟨fun j => ((step * TILE_N + j.1.val : Nat) : Int)⟩
        let offV : Tile .int [TILE_M, TILE_N] :=
          ⟨fun j => (((pid_m * TILE_M + j.1.val) * N + (step * TILE_N + j.2.1.val) : Nat) : Int)⟩
        s₁.AgreeOn (fun r o => fgBwdInnerRead out_ptr out_grad_ptr M N TILE_M TILE_N false pid_m (r, o)) s₂ →
        s₁.regs .int [TILE_M] "m_offsets" = some mOffV →
        s₁.regs .int [TILE_N] "n_offsets" = some nOffV →
        s₁.regs .int [TILE_M, TILE_N] "offsets" = some offV →
        s₁.regs .real [TILE_M, TILE_N] "scale" = some scV →
        ∃ F₁ F₂ scV',
          stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N) s₁ = some F₁ ∧
          stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N) s₂ = some F₂ ∧
          F₁.mem = s₁.mem ∧ F₂.mem = s₂.mem ∧
          F₁.regs .int [TILE_M] "m_offsets" = some mOffV ∧
          F₁.regs .real [TILE_M, TILE_N] "scale" = some scV' ∧
          F₁.AgreeOn (fun r o => fgBwdInnerRead out_ptr out_grad_ptr M N TILE_M TILE_N false pid_m (r, o)) F₂ := by
  intro q mOffV rem
  induction rem with
  | zero =>
    intro step hrem hle s₁ s₂ scV nOffV offV hAg hm _ _ hsc
    have hGe : (N : Int) ≤ ((step * TILE_N : Nat) : Int) := by
      have h1 : N ≤ q * TILE_N := nat_le_cdiv_mul' N TILE_N hTN
      have h2 : q * TILE_N ≤ step * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      omega
    exact ⟨s₁, s₂, scV, stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe,
      stepForRangeIntAux_ge (Nat.ne_of_gt hTN) hGe, rfl, rfl, hm, hsc, hAg⟩
  | succ rem ih =>
    intro step hrem hle s₁ s₂ scV nOffV offV hAg hm hn ho hsc
    have hStepLt : step * TILE_N < N := by
      have hmul : (step + 1) * TILE_N ≤ q * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      have hdm : q * TILE_N ≤ N + TILE_N - 1 := by
        dsimp only [q]; rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
      simp only [Nat.add_mul, Nat.one_mul] at hmul; omega
    let u0₁ := s₁.setReg "_" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    let u0₂ := s₂.setReg "_" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg _ _ _ _
    let maskV : Tile .bool [TILE_M, TILE_N] :=
      ⟨fun j => decide (pid_m * TILE_M + j.1.val < M) && decide (step * TILE_N + j.2.1.val < N)⟩
    let offNatV : Tile .nat [TILE_M, TILE_N] :=
      ⟨fun j => (pid_m * TILE_M + j.1.val) * N + (step * TILE_N + j.2.1.val)⟩
    let nOffV' : Tile .int [TILE_N] := ⟨fun j => (((step + 1) * TILE_N + j.1.val : Nat) : Int)⟩
    let offV' : Tile .int [TILE_M, TILE_N] :=
      ⟨fun j => (((pid_m * TILE_M + j.1.val) * N + ((step + 1) * TILE_N + j.2.1.val) : Nat) : Int)⟩
    let u1₁ := u0₁.setReg "mask" .bool [TILE_M, TILE_N] maskV
    let u1₂ := u0₂.setReg "mask" .bool [TILE_M, TILE_N] maskV
    have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg _ _ _ maskV
    have hMaskStep : ∀ bs : BlockState,
        bs.regs .int [TILE_M] "m_offsets" = some mOffV →
        bs.regs .int [TILE_N] "n_offsets" = some nOffV →
        stepStmt (.assign .bool [TILE_M, TILE_N] "mask"
          (.boolAnd Broadcast.nil.consL.leadR
            (.lt ComparableDType.int Broadcast.scalarR
              (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (M : Int)))
            (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.constInt (N : Int))))) bs =
          some (bs.setReg "mask" .bool [TILE_M, TILE_N] maskV) := by
      intro bs hm' hn'
      have hE : evalOp (shape := [TILE_M, 1]) (.expandDim (shape := [TILE_M]) ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) bs =
          some (Tile.expandDim ⟨1, by simp⟩ mOffV) :=
        evalOp_expandDim_eq ⟨1, by simp⟩ _ bs (by simp [hm'])
      unfold stepStmt; simp only [evalOp, hE, hn', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "mask" .bool [TILE_M, TILE_N]); apply tile_ext; intro j
      simp only [maskV, mOffV, nOffV, Tile.bop, Tile.expandDim, Tile.cop, Tile.scalar,
        Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt]
      congr 1
      · simp only [decide_eq_decide]; change (((pid_m * TILE_M + j.1.val : Nat) : Int) < (M : Int)) ↔ _; omega
      · simp only [decide_eq_decide]; change (((step * TILE_N + j.2.1.val : Nat) : Int) < (N : Int)) ↔ _; omega
    have hOffNat : ∀ bs : BlockState, bs.regs .int [TILE_M, TILE_N] "offsets" = some offV →
        evalOp (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")) bs = some offNatV := by
      intro bs ho'; unfold evalOp; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro j; dsimp only [offNatV, offV]; exact Int.toNat_natCast _
    have hZero : ∀ bs : BlockState, evalOp (.broadcast (.const 0) [TILE_M, TILE_N]) bs = some ⟨fun _ => some 0⟩ := fun _ => by
      unfold evalOp; unfold evalOp; rfl
    obtain ⟨otV, hOt1, hOt2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_M, TILE_N])
      (reg := out_ptr) (off := .castIntToNat (.ref .int [TILE_M, TILE_N] "offsets"))
      (m := .ref .bool [TILE_M, TILE_N] "mask") (oth := .broadcast (.const 0) [TILE_M, TILE_N]) (pad := .zero)
      (ov := offNatV) (mv := maskV) (otv := ⟨fun _ => some 0⟩)
      (hOffNat u1₁ (by simp [u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u1₂ (by rw [← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, ho]))
      (by simp [u1₁, BlockState.setReg]) (by simp [u1₂, BlockState.setReg])
      (hZero u1₁) (hZero u1₂)
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact hAg1.mem ⟨Or.inl rfl, j.1.val, step * TILE_N + j.2.1.val, j.1.isLt, ha.1, ha.2, rfl⟩)
    let u2₁ := u1₁.setReg "out_tile" .real [TILE_M, TILE_N] otV
    let u2₂ := u1₂.setReg "out_tile" .real [TILE_M, TILE_N] otV
    have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg _ _ _ otV
    obtain ⟨ogV, hOg1, hOg2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_M, TILE_N])
      (reg := out_grad_ptr) (off := .castIntToNat (.ref .int [TILE_M, TILE_N] "offsets"))
      (m := .ref .bool [TILE_M, TILE_N] "mask") (oth := .broadcast (.const 0) [TILE_M, TILE_N]) (pad := .zero)
      (ov := offNatV) (mv := maskV) (otv := ⟨fun _ => some 0⟩)
      (hOffNat u2₁ (by simp [u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u2₂ (by rw [← hAg2.regs]; simp [u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (by simp [u2₁, u1₁, BlockState.setReg]) (by simp [u2₂, u1₂, BlockState.setReg])
      (hZero u2₁) (hZero u2₂)
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact hAg2.mem ⟨Or.inr rfl, j.1.val, step * TILE_N + j.2.1.val, j.1.isLt, ha.1, ha.2, rfl⟩)
    let u3₁ := u2₁.setReg "out_grad_tile" .real [TILE_M, TILE_N] ogV
    let u3₂ := u2₂.setReg "out_grad_tile" .real [TILE_M, TILE_N] ogV
    have hAg3 : u3₁.AgreeOn _ u3₂ := hAg2.setReg _ _ _ ogV
    obtain ⟨scV1, hSc1, hSc2, hAg4⟩ := stepStmt_assign_opaque_agree (d := .real) "scale"
      (.add .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "scale")
        (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "out_tile")
          (.ref .real [TILE_M, TILE_N] "out_grad_tile"))) hAg3
      (evalOp_ex_add ⟨scV, by simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hsc]⟩
        (evalOp_ex_mul ⟨otV, by simp [u3₁, u2₁, BlockState.setReg]⟩ ⟨ogV, by simp [u3₁, BlockState.setReg]⟩))
    let u4₁ := u3₁.setReg "scale" .real [TILE_M, TILE_N] scV1
    let u4₂ := u3₂.setReg "scale" .real [TILE_M, TILE_N] scV1
    let u5₁ := u4₁.setReg "n_offsets" .int [TILE_N] nOffV'
    let u5₂ := u4₂.setReg "n_offsets" .int [TILE_N] nOffV'
    let u6₁ := u5₁.setReg "offsets" .int [TILE_M, TILE_N] offV'
    let u6₂ := u5₂.setReg "offsets" .int [TILE_M, TILE_N] offV'
    have hAg6 : u6₁.AgreeOn _ u6₂ := (hAg4.setReg _ _ _ nOffV').setReg _ _ _ offV'
    have hAdvN : ∀ bs : BlockState, bs.regs .int [TILE_N] "n_offsets" = some nOffV →
        stepStmt (.assign .int [TILE_N] "n_offsets"
          (.add .int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.castNatToInt (.constNat TILE_N)))) bs =
          some (bs.setReg "n_offsets" .int [TILE_N] nOffV') := by
      intro bs hn'; unfold stepStmt; simp only [evalOp, hn', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "n_offsets" .int [TILE_N]); apply tile_ext; intro j
      simp only [nOffV', nOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, NumericDType.add,
        Int.ofNat_eq_natCast, ← Int.natCast_add]; congr 1; ring
    have hAdvO : ∀ bs : BlockState, bs.regs .int [TILE_M, TILE_N] "offsets" = some offV →
        stepStmt (.assign .int [TILE_M, TILE_N] "offsets"
          (.add .int Broadcast.scalarR (.ref .int [TILE_M, TILE_N] "offsets") (.castNatToInt (.constNat TILE_N)))) bs =
          some (bs.setReg "offsets" .int [TILE_M, TILE_N] offV') := by
      intro bs ho'; unfold stepStmt; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "offsets" .int [TILE_M, TILE_N]); apply tile_ext; intro j
      simp only [offV', offV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, NumericDType.add,
        Int.ofNat_eq_natCast, ← Int.natCast_add]; congr 1; ring
    have hBody1 : stepStmts (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N) u0₁ = some u6₁ := by
      dsimp only [fgBwdInnerLoop1Body]
      rw [stepStmts.cons_some (s' := u1₁) (hMaskStep u0₁ (by simp [u0₁, BlockState.setReg, hm]) (by simp [u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u2₁) (by unfold stepStmt; rw [hOt1]; rfl)]
      rw [stepStmts.cons_some (s' := u3₁) (by unfold stepStmt; rw [hOg1]; rfl)]
      rw [stepStmts.cons_some (s' := u4₁) hSc1]
      rw [stepStmts.cons_some (s' := u5₁) (hAdvN u4₁ (by simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u6₁) (hAdvO u5₁ (by simp [u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho])), stepStmts.nil]
    have hBody2 : stepStmts (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N) u0₂ = some u6₂ := by
      dsimp only [fgBwdInnerLoop1Body]
      rw [stepStmts.cons_some (s' := u1₂) (hMaskStep u0₂ (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hm]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u2₂) (by unfold stepStmt; rw [hOt2]; rfl)]
      rw [stepStmts.cons_some (s' := u3₂) (by unfold stepStmt; rw [hOg2]; rfl)]
      rw [stepStmts.cons_some (s' := u4₂) hSc2]
      rw [stepStmts.cons_some (s' := u5₂) (hAdvN u4₂ (by rw [← hAg4.regs]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u6₂) (hAdvO u5₂ (by rw [← (hAg4.setReg _ _ _ nOffV').regs]; simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho])), stepStmts.nil]
    obtain ⟨F₁, F₂, scV', hRec1, hRec2, hMem1, hMem2, hmF, hscF, hAgF⟩ :=
      ih (step + 1) (by omega) (by omega) u6₁ u6₂ scV1 hAg6
        (by simp [u6₁, u5₁, u4₁, u3₁, u2₁, u1₁, u0₁, hm])
        (by simp [u6₁, u5₁, nOffV']) (by simp [u6₁, offV'])
        (by simp [u6₁, u5₁, u4₁, BlockState.setReg])
    have hStepAdd : (((step * TILE_N : Nat) : Int) + (TILE_N : Int)) = (((step + 1) * TILE_N : Nat) : Int) := by
      simp only [Nat.add_mul, Nat.one_mul, Int.natCast_add]
    have hS1 : stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₁] at hBody1; rw [hBody1, hStepAdd]; exact hRec1
    have hS2 : stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₂] at hBody2; rw [hBody2, hStepAdd]; exact hRec2
    exact ⟨F₁, F₂, scV', hS1, hS2, hMem1, hMem2, hmF, hscF, hAgF⟩

private theorem fg_bwd_inner_loop2_lockstep (out_ptr out_grad_ptr in_grad_ptr : RegionName)
    (M N TILE_M TILE_N pid_m : Nat) (hTN : 0 < TILE_N)
    (scV : Tile .real [TILE_M]) :
    let q : Nat := (N + TILE_N - 1) / TILE_N
    let mOffV : Tile .int [TILE_M] := ⟨fun j => ((pid_m * TILE_M + j.1.val : Nat) : Int)⟩
    ∀ (rem step : Nat), rem = q - step → step ≤ q →
      ∀ (s₁ s₂ : BlockState),
        let nOffV : Tile .int [TILE_N] := ⟨fun j => ((step * TILE_N + j.1.val : Nat) : Int)⟩
        let offV : Tile .int [TILE_M, TILE_N] :=
          ⟨fun j => (((pid_m * TILE_M + j.1.val) * N + (step * TILE_N + j.2.1.val) : Nat) : Int)⟩
        s₁.AgreeOn (fun r o => fgBwdInnerRead out_ptr out_grad_ptr M N TILE_M TILE_N false pid_m (r, o) ∨
          (r = in_grad_ptr ∧ ∃ i n, i < TILE_M ∧ pid_m * TILE_M + i < M ∧ n < step * TILE_N ∧ n < N ∧
            o = (pid_m * TILE_M + i) * N + n)) s₂ →
        s₁.regs .int [TILE_M] "m_offsets" = some mOffV →
        s₁.regs .int [TILE_N] "n_offsets" = some nOffV →
        s₁.regs .int [TILE_M, TILE_N] "offsets" = some offV →
        s₁.regs .real [TILE_M] "scale" = some scV →
        ∃ F₁ F₂,
          stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) s₁ = some F₁ ∧
          stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
            (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) s₂ = some F₂ ∧
          BlockState.WriteWithin (fgBwdInnerOwn in_grad_ptr M N TILE_M TILE_N false pid_m) s₁ F₁ ∧
          BlockState.WriteWithin (fgBwdInnerOwn in_grad_ptr M N TILE_M TILE_N false pid_m) s₂ F₂ ∧
          F₁.AgreeOn (fun r o => fgBwdInnerRead out_ptr out_grad_ptr M N TILE_M TILE_N false pid_m (r, o) ∨
            fgBwdInnerOwn in_grad_ptr M N TILE_M TILE_N false pid_m (r, o)) F₂ := by
  intro q mOffV rem
  induction rem with
  | zero =>
    intro step hrem hle s₁ s₂ nOffV offV hAg _ _ _ _
    have hNLe : N ≤ step * TILE_N := by
      have h1 : N ≤ q * TILE_N := nat_le_cdiv_mul' N TILE_N hTN
      have h2 : q * TILE_N ≤ step * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      omega
    refine ⟨s₁, s₂, stepForRangeIntAux_ge (Nat.ne_of_gt hTN) (by omega),
      stepForRangeIntAux_ge (Nat.ne_of_gt hTN) (by omega), fun _ _ _ => rfl, fun _ _ _ => rfl,
      agreeOn_mono hAg fun r o ho => ?_⟩
    rcases ho with hRd | ⟨hr, i, n, hi, hm, hn, ho⟩
    · exact Or.inl hRd
    · exact Or.inr ⟨hr, i, n, hi, hm, lt_of_lt_of_le hn hNLe, hn, ho⟩
  | succ rem ih =>
    intro step hrem hle s₁ s₂ nOffV offV hAg hm hn ho hsc
    have hStepLt : step * TILE_N < N := by
      have hmul : (step + 1) * TILE_N ≤ q * TILE_N := Nat.mul_le_mul_right TILE_N (by omega)
      have hdm : q * TILE_N ≤ N + TILE_N - 1 := by
        dsimp only [q]; rw [Nat.mul_comm]; exact Nat.mul_div_le (N + TILE_N - 1) TILE_N
      simp only [Nat.add_mul, Nat.one_mul] at hmul; omega
    let u0₁ := s₁.setReg "_" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    let u0₂ := s₂.setReg "_" .int [] (Tile.scalar ((step * TILE_N : Nat) : Int))
    have hAg0 : u0₁.AgreeOn _ u0₂ := hAg.setReg _ _ _ _
    let maskV : Tile .bool [TILE_M, TILE_N] :=
      ⟨fun j => decide (pid_m * TILE_M + j.1.val < M) && decide (step * TILE_N + j.2.1.val < N)⟩
    let offNatV : Tile .nat [TILE_M, TILE_N] :=
      ⟨fun j => (pid_m * TILE_M + j.1.val) * N + (step * TILE_N + j.2.1.val)⟩
    let nOffV' : Tile .int [TILE_N] := ⟨fun j => (((step + 1) * TILE_N + j.1.val : Nat) : Int)⟩
    let offV' : Tile .int [TILE_M, TILE_N] :=
      ⟨fun j => (((pid_m * TILE_M + j.1.val) * N + ((step + 1) * TILE_N + j.2.1.val) : Nat) : Int)⟩
    let u1₁ := u0₁.setReg "mask" .bool [TILE_M, TILE_N] maskV
    let u1₂ := u0₂.setReg "mask" .bool [TILE_M, TILE_N] maskV
    have hAg1 : u1₁.AgreeOn _ u1₂ := hAg0.setReg _ _ _ maskV
    have hMaskStep : ∀ bs : BlockState,
        bs.regs .int [TILE_M] "m_offsets" = some mOffV →
        bs.regs .int [TILE_N] "n_offsets" = some nOffV →
        stepStmt (.assign .bool [TILE_M, TILE_N] "mask"
          (.boolAnd Broadcast.nil.consL.leadR
            (.lt ComparableDType.int Broadcast.scalarR
              (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (M : Int)))
            (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.constInt (N : Int))))) bs =
          some (bs.setReg "mask" .bool [TILE_M, TILE_N] maskV) := by
      intro bs hm' hn'
      have hE : evalOp (shape := [TILE_M, 1]) (.expandDim (shape := [TILE_M]) ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) bs =
          some (Tile.expandDim ⟨1, by simp⟩ mOffV) :=
        evalOp_expandDim_eq ⟨1, by simp⟩ _ bs (by simp [hm'])
      unfold stepStmt; simp only [evalOp, hE, hn', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "mask" .bool [TILE_M, TILE_N]); apply tile_ext; intro j
      simp only [maskV, mOffV, nOffV, Tile.bop, Tile.expandDim, Tile.cop, Tile.scalar,
        Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt]
      congr 1
      · simp only [decide_eq_decide]; change (((pid_m * TILE_M + j.1.val : Nat) : Int) < (M : Int)) ↔ _; omega
      · simp only [decide_eq_decide]; change (((step * TILE_N + j.2.1.val : Nat) : Int) < (N : Int)) ↔ _; omega
    have hOffNat : ∀ bs : BlockState, bs.regs .int [TILE_M, TILE_N] "offsets" = some offV →
        evalOp (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")) bs = some offNatV := by
      intro bs ho'; unfold evalOp; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro j; dsimp only [offNatV, offV]; exact Int.toNat_natCast _
    have hZero : ∀ bs : BlockState, evalOp (.broadcast (.const 0) [TILE_M, TILE_N]) bs = some ⟨fun _ => some 0⟩ := fun _ => by
      unfold evalOp; unfold evalOp; rfl
    obtain ⟨otV, hOt1, hOt2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_M, TILE_N])
      (reg := out_ptr) (off := .castIntToNat (.ref .int [TILE_M, TILE_N] "offsets"))
      (m := .ref .bool [TILE_M, TILE_N] "mask") (oth := .broadcast (.const 0) [TILE_M, TILE_N]) (pad := .zero)
      (ov := offNatV) (mv := maskV) (otv := ⟨fun _ => some 0⟩)
      (hOffNat u1₁ (by simp [u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u1₂ (by rw [← hAg1.regs]; simp [u1₁, u0₁, BlockState.setReg, ho]))
      (by simp [u1₁, BlockState.setReg]) (by simp [u1₂, BlockState.setReg])
      (hZero u1₁) (hZero u1₂)
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact hAg1.mem (Or.inl ⟨Or.inl rfl, j.1.val, step * TILE_N + j.2.1.val, j.1.isLt, ha.1, ha.2, rfl⟩))
    let u2₁ := u1₁.setReg "out_tile" .real [TILE_M, TILE_N] otV
    let u2₂ := u1₂.setReg "out_tile" .real [TILE_M, TILE_N] otV
    have hAg2 : u2₁.AgreeOn _ u2₂ := hAg1.setReg _ _ _ otV
    obtain ⟨ogV, hOg1, hOg2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_M, TILE_N])
      (reg := out_grad_ptr) (off := .castIntToNat (.ref .int [TILE_M, TILE_N] "offsets"))
      (m := .ref .bool [TILE_M, TILE_N] "mask") (oth := .broadcast (.const 0) [TILE_M, TILE_N]) (pad := .zero)
      (ov := offNatV) (mv := maskV) (otv := ⟨fun _ => some 0⟩)
      (hOffNat u2₁ (by simp [u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u2₂ (by rw [← hAg2.regs]; simp [u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (by simp [u2₁, u1₁, BlockState.setReg]) (by simp [u2₂, u1₂, BlockState.setReg])
      (hZero u2₁) (hZero u2₂)
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact hAg2.mem (Or.inl ⟨Or.inr rfl, j.1.val, step * TILE_N + j.2.1.val, j.1.isLt, ha.1, ha.2, rfl⟩))
    let u3₁ := u2₁.setReg "out_grad_tile" .real [TILE_M, TILE_N] ogV
    let u3₂ := u2₂.setReg "out_grad_tile" .real [TILE_M, TILE_N] ogV
    have hAg3 : u3₁.AgreeOn _ u3₂ := hAg2.setReg _ _ _ ogV
    obtain ⟨igV, hIg1, hIg2, hAg4⟩ := stepStmt_assign_opaque_agree (d := .real) "in_grad_tile"
      (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "out_tile")
        (.sub .real Broadcast.nil.consR.consSame (.ref .real [TILE_M, TILE_N] "out_grad_tile")
          (.expandDim ⟨1, by simp⟩ (.ref .real [TILE_M] "scale")))) hAg3
      (evalOp_ex_mul ⟨otV, by simp [u3₁, u2₁, BlockState.setReg]⟩
        (evalOp_ex_sub ⟨ogV, by simp [u3₁, BlockState.setReg]⟩
          (evalOp_ex_expandDim ⟨1, by simp⟩ ⟨scV, by simp [u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hsc]⟩)))
    let u4₁ := u3₁.setReg "in_grad_tile" .real [TILE_M, TILE_N] igV
    let u4₂ := u3₂.setReg "in_grad_tile" .real [TILE_M, TILE_N] igV
    have hAg4' : u4₁.AgreeOn _ u4₂ := hAg4
    obtain ⟨u5₁, u5₂, hSt1, hSt2, hW1, hW2, hR5, hAg5⟩ := stepStmt_store_region_mask_agree_regs
      (dt := .real) (sh := [TILE_M, TILE_N]) (reg := in_grad_ptr)
      (off := .castIntToNat (.ref .int [TILE_M, TILE_N] "offsets"))
      (val := .ref .real [TILE_M, TILE_N] "in_grad_tile") (m := .ref .bool [TILE_M, TILE_N] "mask")
      (ov := offNatV) (vv := igV) (mv := maskV)
      (own := fgBwdInnerOwn in_grad_ptr M N TILE_M TILE_N false pid_m) hAg4'
      (by simp [u4₁, BlockState.setReg]) (by simp [u4₂, BlockState.setReg])
      (by simp [u4₁, u3₁, u2₁, u1₁, BlockState.setReg]) (by simp [u4₂, u3₂, u2₂, u1₂, BlockState.setReg])
      (hOffNat u4₁ (by simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (hOffNat u4₂ (by rw [← hAg4'.regs]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho]))
      (fun j ha => by
        simp only [maskV, Bool.and_eq_true, decide_eq_true_eq] at ha
        exact ⟨rfl, j.1.val, step * TILE_N + j.2.1.val, j.1.isLt, ha.1, ha.2, rfl⟩)
    let u6₁ := u5₁.setReg "n_offsets" .int [TILE_N] nOffV'
    let u6₂ := u5₂.setReg "n_offsets" .int [TILE_N] nOffV'
    let u7₁ := u6₁.setReg "offsets" .int [TILE_M, TILE_N] offV'
    let u7₂ := u6₂.setReg "offsets" .int [TILE_M, TILE_N] offV'
    have hAdvN : ∀ bs : BlockState, bs.regs .int [TILE_N] "n_offsets" = some nOffV →
        stepStmt (.assign .int [TILE_N] "n_offsets"
          (.add .int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.castNatToInt (.constNat TILE_N)))) bs =
          some (bs.setReg "n_offsets" .int [TILE_N] nOffV') := by
      intro bs hn'; unfold stepStmt; simp only [evalOp, hn', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "n_offsets" .int [TILE_N]); apply tile_ext; intro j
      simp only [nOffV', nOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, NumericDType.add,
        Int.ofNat_eq_natCast, ← Int.natCast_add]; congr 1; ring
    have hAdvO : ∀ bs : BlockState, bs.regs .int [TILE_M, TILE_N] "offsets" = some offV →
        stepStmt (.assign .int [TILE_M, TILE_N] "offsets"
          (.add .int Broadcast.scalarR (.ref .int [TILE_M, TILE_N] "offsets") (.castNatToInt (.constNat TILE_N)))) bs =
          some (bs.setReg "offsets" .int [TILE_M, TILE_N] offV') := by
      intro bs ho'; unfold stepStmt; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
      apply congrArg (bs.setReg "offsets" .int [TILE_M, TILE_N]); apply tile_ext; intro j
      simp only [offV', offV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, NumericDType.add,
        Int.ofNat_eq_natCast, ← Int.natCast_add]; congr 1; ring
    have hBody1 : stepStmts (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) u0₁ = some u7₁ := by
      dsimp only [fgBwdInnerLoop2Body]
      rw [stepStmts.cons_some (s' := u1₁) (hMaskStep u0₁ (by simp [u0₁, BlockState.setReg, hm]) (by simp [u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u2₁) (by unfold stepStmt; rw [hOt1]; rfl)]
      rw [stepStmts.cons_some (s' := u3₁) (by unfold stepStmt; rw [hOg1]; rfl)]
      rw [stepStmts.cons_some (s' := u4₁) hIg1, stepStmts.cons_some (s' := u5₁) hSt1]
      rw [stepStmts.cons_some (s' := u6₁) (hAdvN u5₁ (by rw [hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u7₁) (hAdvO u6₁ (by simp [u6₁, BlockState.setReg, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho])), stepStmts.nil]
    have hBody2 : stepStmts (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) u0₂ = some u7₂ := by
      dsimp only [fgBwdInnerLoop2Body]
      rw [stepStmts.cons_some (s' := u1₂) (hMaskStep u0₂ (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hm]) (by rw [← hAg0.regs]; simp [u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u2₂) (by unfold stepStmt; rw [hOt2]; rfl)]
      rw [stepStmts.cons_some (s' := u3₂) (by unfold stepStmt; rw [hOg2]; rfl)]
      rw [stepStmts.cons_some (s' := u4₂) hIg2, stepStmts.cons_some (s' := u5₂) hSt2]
      rw [stepStmts.cons_some (s' := u6₂) (hAdvN u5₂ (by rw [← hAg5.regs, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hn]))]
      rw [stepStmts.cons_some (s' := u7₂) (hAdvO u6₂ (by rw [← (hAg5.setReg _ _ _ nOffV').regs]; simp [BlockState.setReg, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, ho])), stepStmts.nil]
    have hAg7 : u7₁.AgreeOn (fun r o => fgBwdInnerRead out_ptr out_grad_ptr M N TILE_M TILE_N false pid_m (r, o) ∨
        (r = in_grad_ptr ∧ ∃ i n, i < TILE_M ∧ pid_m * TILE_M + i < M ∧ n < (step + 1) * TILE_N ∧ n < N ∧
          o = (pid_m * TILE_M + i) * N + n)) u7₂ :=
      agreeOn_mono ((hAg5.setReg _ _ _ nOffV').setReg _ _ _ offV') fun r o ho' => by
        rcases ho' with hRd | ⟨hr, i, n, hi, hm', hnS, hnN, ho'⟩
        · exact Or.inl (Or.inl hRd)
        · by_cases hlt : n < step * TILE_N
          · exact Or.inl (Or.inr ⟨hr, i, n, hi, hm', hlt, hnN, ho'⟩)
          · have hIdx : n - step * TILE_N < TILE_N := by simp only [Nat.add_mul, Nat.one_mul] at hnS; omega
            have hEqN : step * TILE_N + (n - step * TILE_N) = n := by omega
            refine Or.inr ⟨⟨⟨i, hi⟩, ⟨⟨n - step * TILE_N, hIdx⟩, PUnit.unit⟩⟩, ?_, hr, ?_⟩
            · simp [maskV, hm', hEqN, hnN]
            · simp [offNatV, hEqN, ho']
    obtain ⟨F₁, F₂, hRec1, hRec2, hRW1, hRW2, hAgF⟩ :=
      ih (step + 1) (by omega) (by omega) u7₁ u7₂ hAg7
        (by simp [u7₁, u6₁, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, hm])
        (by simp [u7₁, u6₁, nOffV']) (by simp [u7₁, offV'])
        (by simp [u7₁, u6₁, BlockState.setReg, hR5]; simp [u4₁, u3₁, u2₁, u1₁, u0₁, BlockState.setReg, hsc])
    have hStepAdd : (((step * TILE_N : Nat) : Int) + (TILE_N : Int)) = (((step + 1) * TILE_N : Nat) : Int) := by
      simp only [Nat.add_mul, Nat.one_mul, Int.natCast_add]
    have hS1 : stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) s₁ = some F₁ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₁] at hBody1; rw [hBody1, hStepAdd]; exact hRec1
    have hS2 : stepForRangeIntAux "_" ((step * TILE_N : Nat) : Int) (N : Int) TILE_N
        (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) s₂ = some F₂ := by
      rw [stepForRangeIntAux_lt (Nat.ne_of_gt hTN) (Int.ofNat_lt.mpr hStepLt)]
      simp only [u0₂] at hBody2; rw [hBody2, hStepAdd]; exact hRec2
    refine ⟨F₁, F₂, hS1, hS2,
      fun r o hnot => (hW1 r o hnot).trans (hRW1 r o hnot),
      fun r o hnot => (hW2 r o hnot).trans (hRW2 r o hnot), hAgF⟩

/-- Row 7 (`softmax_flaggems` backward inner): every written cell lies in `in_grad_ptr` within `[0, M * N)`. -/
theorem softmax_flaggems_backward_inner_foot_inBounds
    (in_grad_ptr : RegionName) (M N TILE_M TILE_N : Nat) (ONE_TILE_PER_CTA : Bool) (G_m : Nat)
    (idx : GridIndex ⟨[G_m]⟩) (r : RegionName) (o : Nat)
    (ha : fgBwdInnerOwn in_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA (idx.toPids 0) (r, o)) :
    o < regionAlloc in_grad_ptr (M * N) r := by
  rcases ha with ⟨rfl, i, n, _, hm, hn, rfl⟩
  have hn' : n < N := by cases ONE_TILE_PER_CTA; exact hn; exact lt_of_lt_of_le hn (Nat.min_le_right _ _)
  have hmS : (idx.toPids 0 * TILE_M + i + 1) * N ≤ M * N := Nat.mul_le_mul_right N hm
  rw [Nat.add_mul, Nat.one_mul] at hmS
  simp only [regionAlloc, ↓reduceIte]; omega

/-- Full structural `GridStructural` theorem for `softmax_flaggems` `backward_inner`
(both `ONE_TILE_PER_CTA = true` and `false`). -/
theorem softmax_flaggems_backward_inner_structural
    (out_ptr out_grad_ptr in_grad_ptr : RegionName) (M N TILE_M TILE_N : Nat) (ONE_TILE_PER_CTA : Bool)
    (G_m : Nat) (hTN : ONE_TILE_PER_CTA = false → 0 < TILE_N) (s : BlockState) :
    GridStructural (backward_inner out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA).toAlgKernel
      ⟨[G_m]⟩
      (fun idx => fgBwdInnerOwn in_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA (idx.toPids 0))
      (fun idx => fgBwdInnerRead out_ptr out_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA (idx.toPids 0))
      (regionAlloc in_grad_ptr (M * N)) s := by
  let kn := (backward_inner out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA).toAlgKernel
  have hProg : ∀ (st : BlockState) (idx : GridIndex ⟨[G_m]⟩),
      ProgramStructural kn
        (fgBwdInnerOwn in_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA (idx.toPids 0))
        (fgBwdInnerRead out_ptr out_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA (idx.toPids 0))
        (st.withGridIndex idx) := by
    intro st idx
    apply ProgramStructural.ofLockstep
    intro st₁ st₂ hAg hpids _ _ _
    let pid_m := idx.toPids 0
    have hp0 : st₁.pids 0 = pid_m := by rw [hpids]; rfl
    let mOffV : Tile .int [TILE_M] := ⟨fun j => ((pid_m * TILE_M + j.1.val : Nat) : Int)⟩
    let nOff0V : Tile .int [TILE_N] := ⟨fun j => (j.1.val : Int)⟩
    let off0V : Tile .int [TILE_M, TILE_N] :=
      ⟨fun j => (((pid_m * TILE_M + j.1.val) * N + j.2.1.val : Nat) : Int)⟩
    let off0NatV : Tile .nat [TILE_M, TILE_N] :=
      ⟨fun j => (pid_m * TILE_M + j.1.val) * N + j.2.1.val⟩
    let mkPre (bs : BlockState) : BlockState :=
      (bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))).setReg "m_offsets" .int [TILE_M] mOffV
    have hPre : ∀ bs : BlockState, bs.pids 0 = pid_m →
        stepStmts (kn.body.take 2) bs = some (mkPre bs) := by
      intro bs h0
      dsimp only [kn, backward_inner, backward_inner_kernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.take, mkPre]
      let p1 := bs.setReg "pid_m" .int [] (Tile.scalar (pid_m : Int))
      let p2 := p1.setReg "m_offsets" .int [TILE_M] mOffV
      rw [stepStmts.cons_some (s' := p1) (by simp [stepStmt, evalOp, p1, h0])]
      rw [stepStmts.cons_some (s' := p2) (by
        have hpm1 : p1.regs .int [] "pid_m" = some (Tile.scalar (pid_m : Int)) := by simp [p1, BlockState.setReg]
        unfold stepStmt; simp only [evalOp, hpm1, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (p1.setReg "m_offsets" .int [TILE_M]); apply tile_ext; intro j
        simp only [mOffV, Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Tile.vec,
          NumericDType.add, NumericDType.mul, Int.ofNat_eq_natCast, ← Int.natCast_mul, ← Int.natCast_add]), stepStmts.nil]
    have hSetNO : ∀ bs : BlockState, bs.regs .int [TILE_M] "m_offsets" = some mOffV →
        stepStmts
          [ .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
          , .assign .int [TILE_M, TILE_N] "offsets"
              (.add .int Broadcast.nil.consL.leadR
                (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
                (.ref .int [TILE_N] "n_offsets")) ] bs =
          some ((bs.setReg "n_offsets" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_M, TILE_N] off0V) := by
      intro bs hm
      let q1 := bs.setReg "n_offsets" .int [TILE_N] nOff0V
      rw [stepStmts.cons_some (s' := q1) (by unfold stepStmt; simp [evalOp, q1, nOff0V])]
      rw [stepStmts.cons_some (s' := q1.setReg "offsets" .int [TILE_M, TILE_N] off0V) (by
        have hE : evalOp (shape := [TILE_M, 1]) (.expandDim (shape := [TILE_M]) ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) q1 =
            some (Tile.expandDim ⟨1, by simp⟩ mOffV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ q1 (by simp [q1, hm])
        have hn1 : q1.regs .int [TILE_N] "n_offsets" = some nOff0V := by simp [q1]
        unfold stepStmt; simp only [evalOp, hE, hn1, Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (q1.setReg "offsets" .int [TILE_M, TILE_N]); apply tile_ext; intro j; rcases j with ⟨j0, j1, ⟨⟩⟩
        simp only [off0V, mOffV, nOff0V, Tile.bop, Tile.expandDim, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
          NumericDType.add, NumericDType.mul, TileShape.dropInsertedIndex]
        rw [← Int.natCast_mul, ← Int.natCast_add]), stepStmts.nil]
    let p2₁ := mkPre st₁; let p2₂ := mkPre st₂
    have hAg2 : p2₁.AgreeOn _ p2₂ := (hAg.setReg _ _ _ _).setReg _ _ _ _
    rcases (by cases ONE_TILE_PER_CTA <;> simp : ONE_TILE_PER_CTA = true ∨ ONE_TILE_PER_CTA = false) with rfl | rfl
    ·
      let mask0V : Tile .bool [TILE_M, TILE_N] :=
        ⟨fun j => decide (pid_m * TILE_M + j.1.val < M) && decide (j.2.1.val < N)⟩
      let t2₁ := (p2₁.setReg "n_offsets" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_M, TILE_N] off0V
      let t2₂ := (p2₂.setReg "n_offsets" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_M, TILE_N] off0V
      let t3₁ := t2₁.setReg "mask" .bool [TILE_M, TILE_N] mask0V
      let t3₂ := t2₂.setReg "mask" .bool [TILE_M, TILE_N] mask0V
      have hAgT3 : t3₁.AgreeOn _ t3₂ := ((hAg2.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      have hMaskStep : ∀ bs : BlockState, bs.regs .int [TILE_M] "m_offsets" = some mOffV →
          bs.regs .int [TILE_N] "n_offsets" = some nOff0V →
          stepStmt (.assign .bool [TILE_M, TILE_N] "mask"
            (.boolAnd Broadcast.nil.consL.leadR
              (.lt ComparableDType.int Broadcast.scalarR
                (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (M : Int)))
              (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.constInt (N : Int))))) bs =
            some (bs.setReg "mask" .bool [TILE_M, TILE_N] mask0V) := by
        intro bs hm' hn'
        have hE : evalOp (shape := [TILE_M, 1]) (.expandDim (shape := [TILE_M]) ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) bs =
            some (Tile.expandDim ⟨1, by simp⟩ mOffV) :=
          evalOp_expandDim_eq ⟨1, by simp⟩ _ bs (by simp [hm'])
        unfold stepStmt; simp only [evalOp, hE, hn', Bind.bind, Option.bind, Option.some.injEq]
        apply congrArg (bs.setReg "mask" .bool [TILE_M, TILE_N]); apply tile_ext; intro j
        simp only [mask0V, mOffV, nOff0V, Tile.bop, Tile.expandDim, Tile.cop, Tile.scalar,
          Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.lt]
        congr 1
        · simp only [decide_eq_decide]; change (((pid_m * TILE_M + j.1.val : Nat) : Int) < (M : Int)) ↔ _; omega
        · simp only [decide_eq_decide]; change ((j.2.1.val : Int) < (N : Int)) ↔ _; omega
      have hOffNat : ∀ bs : BlockState, bs.regs .int [TILE_M, TILE_N] "offsets" = some off0V →
          evalOp (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")) bs = some off0NatV := by
        intro bs ho'; unfold evalOp; simp only [evalOp, ho', Bind.bind, Option.bind, Option.some.injEq]
        apply tile_ext; intro j; dsimp only [off0NatV, off0V]; exact Int.toNat_natCast _
      have hZero : ∀ bs : BlockState, evalOp (.broadcast (.const 0) [TILE_M, TILE_N]) bs = some ⟨fun _ => some 0⟩ := fun _ => by
        unfold evalOp; unfold evalOp; rfl
      obtain ⟨otV, hOt1, hOt2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_M, TILE_N])
        (reg := out_ptr) (off := .castIntToNat (.ref .int [TILE_M, TILE_N] "offsets"))
        (m := .ref .bool [TILE_M, TILE_N] "mask") (oth := .broadcast (.const 0) [TILE_M, TILE_N]) (pad := .zero)
        (ov := off0NatV) (mv := mask0V) (otv := ⟨fun _ => some 0⟩)
        (hOffNat t3₁ (by simp [t3₁, t2₁, BlockState.setReg])) (hOffNat t3₂ (by simp [t3₂, t2₂, BlockState.setReg]))
        (by simp [t3₁, BlockState.setReg]) (by simp [t3₂, BlockState.setReg])
        (hZero t3₁) (hZero t3₂)
        (fun j ha => by
          simp only [mask0V, Bool.and_eq_true, decide_eq_true_eq] at ha
          exact hAgT3.mem ⟨Or.inl rfl, j.1.val, j.2.1.val, j.1.isLt, ha.1, lt_min j.2.1.isLt ha.2, rfl⟩)
      let t4₁ := t3₁.setReg "out_tile" .real [TILE_M, TILE_N] otV
      let t4₂ := t3₂.setReg "out_tile" .real [TILE_M, TILE_N] otV
      have hAgT4 : t4₁.AgreeOn _ t4₂ := hAgT3.setReg _ _ _ otV
      obtain ⟨ogV, hOg1, hOg2, _⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [TILE_M, TILE_N])
        (reg := out_grad_ptr) (off := .castIntToNat (.ref .int [TILE_M, TILE_N] "offsets"))
        (m := .ref .bool [TILE_M, TILE_N] "mask") (oth := .broadcast (.const 0) [TILE_M, TILE_N]) (pad := .zero)
        (ov := off0NatV) (mv := mask0V) (otv := ⟨fun _ => some 0⟩)
        (hOffNat t4₁ (by simp [t4₁, t3₁, t2₁, BlockState.setReg])) (hOffNat t4₂ (by simp [t4₂, t3₂, t2₂, BlockState.setReg]))
        (by simp [t4₁, t3₁, BlockState.setReg]) (by simp [t4₂, t3₂, BlockState.setReg])
        (hZero t4₁) (hZero t4₂)
        (fun j ha => by
          simp only [mask0V, Bool.and_eq_true, decide_eq_true_eq] at ha
          exact hAgT4.mem ⟨Or.inr rfl, j.1.val, j.2.1.val, j.1.isLt, ha.1, lt_min j.2.1.isLt ha.2, rfl⟩)
      let t5₁ := t4₁.setReg "out_grad_tile" .real [TILE_M, TILE_N] ogV
      let t5₂ := t4₂.setReg "out_grad_tile" .real [TILE_M, TILE_N] ogV
      have hAgT5 : t5₁.AgreeOn _ t5₂ := hAgT4.setReg _ _ _ ogV
      obtain ⟨scV, hSc1, hSc2, hAgT6⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := [TILE_M]) "scale"
        (.reduceSum ⟨1, by simp⟩ false
          (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "out_tile")
            (.ref .real [TILE_M, TILE_N] "out_grad_tile"))) hAgT5
        (evalOp_ex_reduceSum (sh := [TILE_M, TILE_N]) ⟨1, by simp⟩ false (evalOp_ex_mul ⟨otV, by simp [t5₁, t4₁, BlockState.setReg]⟩ ⟨ogV, by simp [t5₁, BlockState.setReg]⟩))
      let t6₁ := t5₁.setReg "scale" .real [TILE_M] scV; let t6₂ := t5₂.setReg "scale" .real [TILE_M] scV
      have hAgT6' : t6₁.AgreeOn _ t6₂ := hAgT6
      obtain ⟨igV, hIg1, hIg2, hAgT7⟩ := stepStmt_assign_opaque_agree (d := .real) "in_grad_tile"
        (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "out_tile")
          (.sub .real Broadcast.nil.consR.consSame (.ref .real [TILE_M, TILE_N] "out_grad_tile")
            (.expandDim ⟨1, by simp⟩ (.ref .real [TILE_M] "scale")))) hAgT6'
        (evalOp_ex_mul ⟨otV, by simp [t6₁, t5₁, t4₁, BlockState.setReg]⟩
          (evalOp_ex_sub ⟨ogV, by simp [t6₁, t5₁, BlockState.setReg]⟩
            (evalOp_ex_expandDim ⟨1, by simp⟩ ⟨scV, by simp [t6₁, BlockState.setReg]⟩)))
      let t7₁ := t6₁.setReg "in_grad_tile" .real [TILE_M, TILE_N] igV
      let t7₂ := t6₂.setReg "in_grad_tile" .real [TILE_M, TILE_N] igV
      have hAgT7' : t7₁.AgreeOn _ t7₂ := hAgT7
      obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, _, hAgF⟩ := stepStmt_store_region_mask_agree_regs
        (dt := .real) (sh := [TILE_M, TILE_N]) (reg := in_grad_ptr)
        (off := .castIntToNat (.ref .int [TILE_M, TILE_N] "offsets"))
        (val := .ref .real [TILE_M, TILE_N] "in_grad_tile") (m := .ref .bool [TILE_M, TILE_N] "mask")
        (ov := off0NatV) (vv := igV) (mv := mask0V)
        (own := fgBwdInnerOwn in_grad_ptr M N TILE_M TILE_N true pid_m) hAgT7'
        (by simp [t7₁, BlockState.setReg]) (by simp [t7₂, BlockState.setReg])
        (by simp [t7₁, t6₁, t5₁, t4₁, t3₁, BlockState.setReg]) (by simp [t7₂, t6₂, t5₂, t4₂, t3₂, BlockState.setReg])
        (hOffNat t7₁ (by simp [t7₁, t6₁, t5₁, t4₁, t3₁, t2₁, BlockState.setReg]))
        (hOffNat t7₂ (by simp [t7₂, t6₂, t5₂, t4₂, t3₂, t2₂, BlockState.setReg]))
        (fun j ha => by
          simp only [mask0V, Bool.and_eq_true, decide_eq_true_eq] at ha
          exact ⟨rfl, j.1.val, j.2.1.val, j.1.isLt, ha.1, lt_min j.2.1.isLt ha.2, rfl⟩)
      let tBranch : List Stmt :=
        [ .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
        , .assign .int [TILE_M, TILE_N] "offsets"
            (.add .int Broadcast.nil.consL.leadR
              (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
              (.ref .int [TILE_N] "n_offsets"))
        , .assign .bool [TILE_M, TILE_N] "mask"
            (.boolAnd Broadcast.nil.consL.leadR
              (.lt ComparableDType.int Broadcast.scalarR
                (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (M : Int)))
              (.lt ComparableDType.int Broadcast.scalarR (.ref .int [TILE_N] "n_offsets") (.constInt (N : Int))))
        , .assign .real [TILE_M, TILE_N] "out_tile"
            (.load .real (.region out_ptr (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")))
              (.maskOther (.ref .bool [TILE_M, TILE_N] "mask") (.broadcast (.const 0) [TILE_M, TILE_N])))
        , .assign .real [TILE_M, TILE_N] "out_grad_tile"
            (.load .real (.region out_grad_ptr (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")))
              (.maskOther (.ref .bool [TILE_M, TILE_N] "mask") (.broadcast (.const 0) [TILE_M, TILE_N])))
        , .assign .real [TILE_M] "scale"
            (.reduceSum ⟨1, by simp⟩ false
              (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "out_tile")
                (.ref .real [TILE_M, TILE_N] "out_grad_tile")))
        , .assign .real [TILE_M, TILE_N] "in_grad_tile"
            (.mul .real Broadcast.nil.consSame.consSame (.ref .real [TILE_M, TILE_N] "out_tile")
              (.sub .real Broadcast.nil.consR.consSame (.ref .real [TILE_M, TILE_N] "out_grad_tile")
                (.expandDim ⟨1, by simp⟩ (.ref .real [TILE_M] "scale"))))
        , .store .real [TILE_M, TILE_N] (.region in_grad_ptr (.castIntToNat (.ref .int [TILE_M, TILE_N] "offsets")))
            (.ref .real [TILE_M, TILE_N] "in_grad_tile") (.mask (.ref .bool [TILE_M, TILE_N] "mask")) ]
      have hTB1 : stepStmts tBranch p2₁ = some F₁ := by
        rw [← List.take_append_drop 2 tBranch]; dsimp only [tBranch, List.take, List.drop]
        rw [stepStmts.append_some (s' := t2₁) (hSetNO p2₁ (by simp [p2₁, mkPre]))]
        rw [stepStmts.cons_some (s' := t3₁) (hMaskStep t2₁ (by simp [t2₁, p2₁, mkPre]) (by simp [t2₁]))]
        rw [stepStmts.cons_some (s' := t4₁) (by unfold stepStmt; rw [hOt1]; rfl)]
        rw [stepStmts.cons_some (s' := t5₁) (by unfold stepStmt; rw [hOg1]; rfl)]
        rw [stepStmts.cons_some (s' := t6₁) hSc1, stepStmts.cons_some (s' := t7₁) hIg1]
        rw [stepStmts.cons_some (s' := F₁) hSt1, stepStmts.nil]
      have hTB2 : stepStmts tBranch p2₂ = some F₂ := by
        rw [← List.take_append_drop 2 tBranch]; dsimp only [tBranch, List.take, List.drop]
        rw [stepStmts.append_some (s' := t2₂) (hSetNO p2₂ (by simp [p2₂, mkPre]))]
        rw [stepStmts.cons_some (s' := t3₂) (hMaskStep t2₂ (by simp [t2₂, p2₂, mkPre]) (by simp [t2₂]))]
        rw [stepStmts.cons_some (s' := t4₂) (by unfold stepStmt; rw [hOt2]; rfl)]
        rw [stepStmts.cons_some (s' := t5₂) (by unfold stepStmt; rw [hOg2]; rfl)]
        rw [stepStmts.cons_some (s' := t6₂) hSc2, stepStmts.cons_some (s' := t7₂) hIg2]
        rw [stepStmts.cons_some (s' := F₂) hSt2, stepStmts.nil]
      have hStitch : ∀ bs F, bs.pids 0 = pid_m → stepStmts tBranch (mkPre bs) = some F → exec kn bs = some F := by
        intro bs F h0 htb
        change stepStmts kn.body bs = some F
        rw [← List.take_append_drop 2 kn.body, stepStmts.append_some (hPre bs h0)]
        obtain ⟨eb, hD⟩ : ∃ eb, kn.body.drop 2 = [.ifThenElse (.constBool true) tBranch eb] := ⟨_, rfl⟩
        rw [hD, stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (b := true) (by simp [evalOp])]; exact htb), stepStmts.nil]
      refine ⟨F₁, F₂, hStitch st₁ F₁ hp0 hTB1, hStitch st₂ F₂ (by rw [← hAg.pids]; exact hp0) hTB2,
        hW1, hW2, agreeOn_mono hAgF fun r o ho => ?_⟩
      rcases ho with ⟨hr, i, n, hi, hm, hn, ho⟩
      exact Or.inr ⟨⟨⟨i, hi⟩, ⟨⟨n, lt_of_lt_of_le hn (Nat.min_le_left _ _)⟩, PUnit.unit⟩⟩,
        by simpa [mask0V, pid_m] using And.intro hm (lt_of_lt_of_le hn (Nat.min_le_right _ _)), hr, ho⟩
    ·
      have hTNPos : 0 < TILE_N := hTN rfl
      let q : Nat := (N + TILE_N - 1) / TILE_N
      let sc0V : Tile .real [TILE_M, TILE_N] := ⟨fun _ => some 0⟩
      let e1₁ := p2₁.setReg "scale" .real [TILE_M, TILE_N] sc0V
      let e1₂ := p2₂.setReg "scale" .real [TILE_M, TILE_N] sc0V
      let e3₁ := (e1₁.setReg "n_offsets" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_M, TILE_N] off0V
      let e3₂ := (e1₂.setReg "n_offsets" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_M, TILE_N] off0V
      have hAgE3 : e3₁.AgreeOn _ e3₂ := ((hAg2.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨e4₁, e4₂, sc1V, hL1_1, hL1_2, hMem1, hMem2, hm4, hsc4, hAgE4⟩ :=
        fg_bwd_inner_loop1_lockstep out_ptr out_grad_ptr M N TILE_M TILE_N pid_m hTNPos q 0 (Nat.sub_zero _).symm (Nat.zero_le _)
          e3₁ e3₂ sc0V hAgE3
          (by simp [e3₁, e1₁, p2₁, mkPre, mOffV])
          (by simpa [nOff0V] using (by simp [e3₁] : e3₁.regs .int [TILE_N] "n_offsets" = some nOff0V))
          (by simpa [off0V] using (by simp [e3₁] : e3₁.regs .int [TILE_M, TILE_N] "offsets" = some off0V))
          (by simp [e3₁, e1₁])
      obtain ⟨scRedV, hSR1, hSR2, hAgE5⟩ := stepStmt_assign_opaque_agree (d := .real) (sh := [TILE_M]) "scale"
        (.reduceSum ⟨1, by simp⟩ false (.ref .real [TILE_M, TILE_N] "scale")) hAgE4
        (evalOp_ex_reduceSum (sh := [TILE_M, TILE_N]) ⟨1, by simp⟩ false ⟨sc1V, by simp [hsc4]⟩)
      let e5₁ := e4₁.setReg "scale" .real [TILE_M] scRedV
      let e5₂ := e4₂.setReg "scale" .real [TILE_M] scRedV
      let e7₁ := (e5₁.setReg "n_offsets" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_M, TILE_N] off0V
      let e7₂ := (e5₂.setReg "n_offsets" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_M, TILE_N] off0V
      have hAgE7 : e7₁.AgreeOn (fun r o => fgBwdInnerRead out_ptr out_grad_ptr M N TILE_M TILE_N false pid_m (r, o) ∨
          (r = in_grad_ptr ∧ ∃ i n, i < TILE_M ∧ pid_m * TILE_M + i < M ∧ n < 0 * TILE_N ∧ n < N ∧
            o = (pid_m * TILE_M + i) * N + n)) e7₂ :=
        agreeOn_mono ((hAgE5.setReg _ _ _ nOff0V).setReg _ _ _ off0V) fun _ _ ho => by
          rcases ho with hRd | ⟨_, _, n, _, _, hn0, _⟩
          · exact hRd
          · omega
      obtain ⟨F₁, F₂, hL2_1, hL2_2, hW1, hW2, hAgF⟩ :=
        fg_bwd_inner_loop2_lockstep out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N pid_m hTNPos scRedV
          q 0 (Nat.sub_zero _).symm (Nat.zero_le _) e7₁ e7₂ hAgE7
          (by simp [e7₁, e5₁, hm4])
          (by simpa [nOff0V] using (by simp [e7₁] : e7₁.regs .int [TILE_N] "n_offsets" = some nOff0V))
          (by simpa [off0V] using (by simp [e7₁] : e7₁.regs .int [TILE_M, TILE_N] "offsets" = some off0V))
          (by simp [e7₁, e5₁])
      let eBranch : List Stmt :=
        [ .assign .real [TILE_M, TILE_N] "scale" (.full [TILE_M, TILE_N] (.const 0))
        , .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
        , .assign .int [TILE_M, TILE_N] "offsets"
            (.add .int Broadcast.nil.consL.leadR
              (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
              (.ref .int [TILE_N] "n_offsets"))
        , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
            (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N)
        , .assign .real [TILE_M] "scale" (.reduceSum ⟨1, by simp⟩ false (.ref .real [TILE_M, TILE_N] "scale"))
        , .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
        , .assign .int [TILE_M, TILE_N] "offsets"
            (.add .int Broadcast.nil.consL.leadR
              (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
              (.ref .int [TILE_N] "n_offsets"))
        , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
            (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) ]
      have hEB : ∀ p2 e1 e3 e4 e5 e7 F,
          p2.regs .int [TILE_M] "m_offsets" = some mOffV →
          e1 = p2.setReg "scale" .real [TILE_M, TILE_N] sc0V →
          e3 = (e1.setReg "n_offsets" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_M, TILE_N] off0V →
          stepForRangeIntAux "_" 0 (N : Int) TILE_N (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N) e3 = some e4 →
          stepStmt (.assign .real [TILE_M] "scale" (.reduceSum ⟨1, by simp⟩ false (.ref .real [TILE_M, TILE_N] "scale"))) e4 = some e5 →
          e5.regs .int [TILE_M] "m_offsets" = some mOffV →
          e7 = (e5.setReg "n_offsets" .int [TILE_N] nOff0V).setReg "offsets" .int [TILE_M, TILE_N] off0V →
          stepForRangeIntAux "_" 0 (N : Int) TILE_N (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) e7 = some F →
          stepStmts eBranch p2 = some F := by
        intro p2 e1 e3 e4 e5 e7 F hm2 he1 he3 hl1 hsr hm5 he7 hl2
        dsimp only [eBranch]
        rw [stepStmts.cons_some (s' := e1) (by rw [he1]; unfold stepStmt; unfold evalOp; simp [sc0V])]
        have hMid : stepStmts
            [ .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
            , .assign .int [TILE_M, TILE_N] "offsets"
                (.add .int Broadcast.nil.consL.leadR
                  (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
                  (.ref .int [TILE_N] "n_offsets"))
            , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
                (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N)
            , .assign .real [TILE_M] "scale" (.reduceSum ⟨1, by simp⟩ false (.ref .real [TILE_M, TILE_N] "scale"))
            , .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
            , .assign .int [TILE_M, TILE_N] "offsets"
                (.add .int Broadcast.nil.consL.leadR
                  (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
                  (.ref .int [TILE_N] "n_offsets"))
            , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
                (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) ] e1 = some F := by
          rw [show ([ .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
            , .assign .int [TILE_M, TILE_N] "offsets"
                (.add .int Broadcast.nil.consL.leadR
                  (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
                  (.ref .int [TILE_N] "n_offsets"))
            , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
                (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N)
            , .assign .real [TILE_M] "scale" (.reduceSum ⟨1, by simp⟩ false (.ref .real [TILE_M, TILE_N] "scale"))
            , .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
            , .assign .int [TILE_M, TILE_N] "offsets"
                (.add .int Broadcast.nil.consL.leadR
                  (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
                  (.ref .int [TILE_N] "n_offsets"))
            , .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
                (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) ] : List Stmt) =
              [ .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
              , .assign .int [TILE_M, TILE_N] "offsets"
                  (.add .int Broadcast.nil.consL.leadR
                    (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
                    (.ref .int [TILE_N] "n_offsets")) ] ++
              [ .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
                  (fgBwdInnerLoop1Body out_ptr out_grad_ptr M N TILE_M TILE_N)
              , .assign .real [TILE_M] "scale" (.reduceSum ⟨1, by simp⟩ false (.ref .real [TILE_M, TILE_N] "scale")) ] ++
              [ .assign .int [TILE_N] "n_offsets" (.castNatToInt (.arange TILE_N))
              , .assign .int [TILE_M, TILE_N] "offsets"
                  (.add .int Broadcast.nil.consL.leadR
                    (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [TILE_M] "m_offsets")) (.constInt (N : Int)))
                    (.ref .int [TILE_N] "n_offsets")) ] ++
              [ .forRangeInt "_" (.constInt 0) (.constInt (N : Int)) (.constNat TILE_N)
                  (fgBwdInnerLoop2Body out_ptr out_grad_ptr in_grad_ptr M N TILE_M TILE_N) ] from rfl]
          rw [List.append_assoc, List.append_assoc]
          rw [stepStmts.append_some (s' := e3) (by rw [he3]; exact hSetNO e1 (by rw [he1]; simp [BlockState.setReg, hm2]))]
          rw [stepStmts.append_some (s' := e5) (by
            rw [stepStmts.cons_some (s' := e4) (by
              rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (N : Int)) (stepV := TILE_N)
                (by simp) (by simp) (by simp)]; exact hl1)]
            rw [stepStmts.cons_some (s' := e5) hsr, stepStmts.nil])]
          rw [stepStmts.append_some (s' := e7) (by rw [he7]; exact hSetNO e5 hm5)]
          rw [stepStmts.cons_some (by
            rw [stepStmt_forRangeInt_eq (loV := 0) (hiV := (N : Int)) (stepV := TILE_N)
              (by simp) (by simp) (by simp)]; exact hl2), stepStmts.nil]
        exact hMid
      have hEB1 := hEB p2₁ e1₁ e3₁ e4₁ e5₁ e7₁ F₁ (by simp [p2₁, mkPre]) rfl rfl
        (by simpa using hL1_1) hSR1 (by simp [e5₁, hm4, mOffV]) rfl (by simpa using hL2_1)
      have hEB2 := hEB p2₂ e1₂ e3₂ e4₂ e5₂ e7₂ F₂ (by simp [p2₂, mkPre]) rfl rfl
        (by simpa using hL1_2) hSR2 (by rw [show e5₂.regs = e5₁.regs from hAgE5.regs.symm]; simp [e5₁, hm4, mOffV]) rfl (by simpa using hL2_2)
      have hStitch : ∀ bs F, bs.pids 0 = pid_m → stepStmts eBranch (mkPre bs) = some F → exec kn bs = some F := by
        intro bs F h0 heb
        change stepStmts kn.body bs = some F
        rw [← List.take_append_drop 2 kn.body, stepStmts.append_some (hPre bs h0)]
        obtain ⟨tb, hD⟩ : ∃ tb, kn.body.drop 2 = [.ifThenElse (.constBool false) tb eBranch] := ⟨_, rfl⟩
        rw [hD, stepStmts.cons_some (by rw [stepStmt_ifThenElse_eq (b := false) (by simp [evalOp])]; exact heb), stepStmts.nil]
      refine ⟨F₁, F₂, hStitch st₁ F₁ hp0 hEB1, hStitch st₂ F₂ (by rw [← hAg.pids]; exact hp0) hEB2,
        fun r o hnot => ?_, fun r o hnot => ?_, agreeOn_mono hAgF fun _ _ ho => Or.inr ho⟩
      · have : e7₁.mem = st₁.mem := by simp only [e7₁, e5₁, BlockState.setReg, hMem1, e3₁, e1₁, p2₁, mkPre]
        rw [← this]; exact hW1 r o hnot
      · have : e7₂.mem = st₂.mem := by simp only [e7₂, e5₂, BlockState.setReg, hMem2, e3₂, e1₂, p2₂, mkPre]
        rw [← this]; exact hW2 r o hnot
  refine GridStructural.ofProgram (fun idx => hProg s idx)
    (fun st idx F _ _ hE => ?_) (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => ?_)
    (softmax_flaggems_backward_inner_foot_inBounds in_grad_ptr M N TILE_M TILE_N ONE_TILE_PER_CTA G_m)
  · have hP := hProg st idx
    have hEq : F = hP.choose := Option.some.inj (hE.symm.trans hP.choose_spec.1)
    rw [hEq]; exact hP.choose_spec.2.1
  · rcases h₁ with ⟨_, i1, n1, hi1, _, hn1, ho1⟩
    rcases h₂ with ⟨_, i2, n2, hi2, _, hn2, ho2⟩
    have hn1' : n1 < N := by cases ONE_TILE_PER_CTA; exact hn1; exact lt_of_lt_of_le hn1 (Nat.min_le_right _ _)
    have hn2' : n2 < N := by cases ONE_TILE_PER_CTA; exact hn2; exact lt_of_lt_of_le hn2 (Nat.min_le_right _ _)
    exact hne (grid1_ext (fg_bwd_inner_addr_injective hi1 hi2 hn1' hn2' (ho1.symm.trans ho2)))

end SoftmaxFlaggemsRow

/-! ### Section 12: Concrete Zero-Binder Structural Witnesses -/

section ConcreteWitnesses

open VeriTile.Bench.Repairs

/-- Canonical zero-initialized `BlockState` used by zero-binder structural witnesses. -/
def witnessInitState : BlockState :=
  { mem := fun _ _ => ⟨.real, some 0⟩
  , regs := fun _ _ _ => none
  , pids := fun _ => 0 }

/-- Zero-binder concrete witness for `kldiv_compute` (`N = 5`, `BLOCK_SIZE = 4`, `G = 2`):
an ordinary whole-grid launch exists, and both the out-of-bounds tail cell `("out", 5)` and
input cell `("x", 0)` are preserved untouched. -/
theorem witness_kldiv_compute_launch_and_frame :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (KldivCompute.KernelDSL.originalForKernel .fp32 .fp32 .fp32 "x" "y" "out" 5 4).toAlgKernel
      ⟨[2]⟩ witnessInitState F) ∧
      F.mem "out" 5 = witnessInitState.mem "out" 5 ∧
      F.mem "x" 0 = witnessInitState.mem "x" 0 := by
  have hs := kldiv_compute_structural "x" "y" "out" 5 4 2 witnessInitState
  obtain ⟨F, ⟨hLaunch⟩⟩ := hs.launch_exists
  refine ⟨F, ⟨hLaunch⟩, ?_, ?_⟩
  · exact hs.frame F hLaunch "out" 5 (fun _ ⟨_, _, _, hlt, ho⟩ => by omega)
  · exact hs.frame F hLaunch "x" 0 (fun _ ⟨hr, _⟩ => absurd hr (by decide))

/-- Zero-binder concrete `merged_read_locality` witness for `kldiv_triton` (`forwardTemplateKernel`,
`n_cols = 3`, `BLOCK_SIZE = 4`, `strides = 4`, `logTarget = false`, `reduction = 0`, `rows = 2`):
mutating row 1's inputs `("y", 4)` and `("gt", 5)` AND row 0's initial output cell `("loss", 0)`
leaves row 0's final output cells `("loss", 0)` and `("loss", 2)` identical across any two
ordinary whole-grid launches. -/
theorem witness_kldiv_triton_merged_read_locality :
    let kn := (KldivTriton.forwardTemplateKernel "y" "gt" "loss" 4 4 4 3 4 false 0).toAlgKernel
    let mMut : RegionName → Nat → MemCell := fun r o =>
      if ((r = "y" ∧ o = 4) ∨ (r = "gt" ∧ o = 5)) ∨ (r = "loss" ∧ o = 0) then ⟨.real, some 7⟩
      else witnessInitState.mem r o
    (∃ F₁, Nonempty (Kernel.GridLaunchedOrdinary kn ⟨[2]⟩ witnessInitState F₁)) ∧
    (∃ F₂, Nonempty (Kernel.GridLaunchedOrdinary kn ⟨[2]⟩ { witnessInitState with mem := mMut } F₂)) ∧
    (∀ F₁ F₂,
      Kernel.GridLaunchedOrdinary kn ⟨[2]⟩ witnessInitState F₁ →
      Kernel.GridLaunchedOrdinary kn ⟨[2]⟩ { witnessInitState with mem := mMut } F₂ →
      F₂.mem "loss" 0 = F₁.mem "loss" 0 ∧ F₂.mem "loss" 2 = F₁.mem "loss" 2) := by
  intro kn mMut
  have hs₁ := kldiv_triton_forward_structural "y" "gt" "loss" 4 4 4 3 4 2 2 false 0
    (by decide) (by decide) (by decide) witnessInitState
  have hs₂ := kldiv_triton_forward_structural "y" "gt" "loss" 4 4 4 3 4 2 2 false 0
    (by decide) (by decide) (by decide) { witnessInitState with mem := mMut }
  refine ⟨hs₁.launch_exists, hs₂.launch_exists, fun F₁ F₂ hL₁ hL₂ => ?_⟩
  let idx0 : GridIndex ⟨[2]⟩ := fun ax =>
    ⟨0, by cases ax with | mk v hv => cases v with | zero => simp [Grid.dim] | succ _ => simp [Grid.rank] at hv⟩
  have hP0 : idx0.toPids 0 = 0 := by simp [idx0, GridIndex.toPids, Grid.rank]
  have hAg0 : ∀ r o, kldivTritonFwdRead "y" "gt" 4 4 3 (idx0.toPids 0) (r, o) →
      mMut r o = witnessInitState.mem r o := by
    intro r o hr
    rw [hP0] at hr
    rcases hr with ⟨rfl, col, hcol, ho⟩ | ⟨rfl, col, hcol, ho⟩
    · simp only [mMut]
      rw [if_neg (fun hBad => by
        rcases hBad with (⟨_, h⟩ | ⟨h, _⟩) | ⟨h, _⟩
        · omega
        · exact absurd h (by decide)
        · exact absurd h (by decide))]
    · simp only [mMut]
      rw [if_neg (fun hBad => by
        rcases hBad with (⟨h, _⟩ | ⟨_, h⟩) | ⟨h, _⟩
        · exact absurd h (by decide)
        · omega
        · exact absurd h (by decide))]
  refine ⟨hs₁.merged_read_locality mMut F₁ F₂ hL₁ hL₂ idx0 hAg0 "loss" 0 ?_,
          hs₁.merged_read_locality mMut F₁ F₂ hL₁ hL₂ idx0 hAg0 "loss" 2 ?_⟩
  · rw [hP0]; exact ⟨rfl, 0, by decide, by decide⟩
  · rw [hP0]; exact ⟨rfl, 2, by decide, by decide⟩

/-- Zero-binder concrete witness for `decay_cumsum` (`forwardKernel`, `.fp32`,
`BT = 2`, `BK = 4`, `DK = 5`, `s_qk_h = 16`, grid `(2, 1, 1)`):
an ordinary whole-grid launch exists, and both the exterior cell `("g_o", 10)` (`t ≥ BT = 2`) and
input cell `("g", 0)` are preserved untouched. -/
theorem witness_decay_cumsum_launch_and_frame :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (VeriTile.Bench.Repairs.DecayCumsum.forwardKernel .fp32 "g" "g_o" 16 5 1 1 1 2 2 4 5 1.0).toAlgKernel
      ⟨[2, 1, 1]⟩ witnessInitState F) ∧
      F.mem "g_o" 10 = witnessInitState.mem "g_o" 10 ∧
      F.mem "g" 0 = witnessInitState.mem "g" 0 := by
  have hs := decay_cumsum_forward_structural .fp32 "g" "g_o" 16 5 1 1 1 2 2 4 5 1.0 2 1 1
    (by decide) (by decide) (by decide) witnessInitState
  obtain ⟨F, ⟨hLaunch⟩⟩ := hs.launch_exists
  refine ⟨F, ⟨hLaunch⟩, ?_, ?_⟩
  · exact hs.frame F hLaunch "g_o" 10 (fun idx ⟨_, t, l, ht, hl, hk, ho⟩ => by
      have hp1 : idx.toPids 1 < 1 := by
        simp [GridIndex.toPids, Grid.rank]
      have hp2 : idx.toPids 2 < 1 := by
        simp [GridIndex.toPids, Grid.rank]
      omega)
  · exact hs.frame F hLaunch "g" 0 (fun _ ⟨hr, _⟩ => absurd hr (by decide))

/-- Zero-binder concrete `merged_read_locality` + frame witness for `softmax_flaggems`
(`forward_inner`, multi-tile `ONE_TILE_PER_CTA = false`, `M = 2`, `N = 6`, `TILE_N = 4`, `G_m = 2`):
mutating row 1's input `("inp", 6)` and row 0's initial output `("out", 1)` leaves row 0's final
output cells `("out", 0)` and `("out", 5)` identical across any two ordinary whole-grid launches,
while preserving exterior cell `("out", 12)`. -/
theorem witness_softmax_flaggems_merged_read_locality :
    let kn := (SoftmaxFlaggemsFiniteSeedV2.forward_inner "out" "inp" 2 6 4 false).toAlgKernel
    let mMut : RegionName → Nat → MemCell := fun r o =>
      if (r = "inp" ∧ o = 6) ∨ (r = "out" ∧ o = 1) then ⟨.real, some 3⟩
      else witnessInitState.mem r o
    (∃ F₁, Nonempty (Kernel.GridLaunchedOrdinary kn ⟨[2]⟩ witnessInitState F₁) ∧
      F₁.mem "out" 12 = witnessInitState.mem "out" 12) ∧
    (∃ F₂, Nonempty (Kernel.GridLaunchedOrdinary kn ⟨[2]⟩ { witnessInitState with mem := mMut } F₂)) ∧
    (∀ F₁ F₂,
      Kernel.GridLaunchedOrdinary kn ⟨[2]⟩ witnessInitState F₁ →
      Kernel.GridLaunchedOrdinary kn ⟨[2]⟩ { witnessInitState with mem := mMut } F₂ →
      F₂.mem "out" 0 = F₁.mem "out" 0 ∧ F₂.mem "out" 5 = F₁.mem "out" 5) := by
  intro kn mMut
  have hs₁ := softmax_flaggems_forward_inner_structural "out" "inp" 2 6 4 false 2
    (by decide) (fun _ => by decide) (by decide) witnessInitState
  have hs₂ := softmax_flaggems_forward_inner_structural "out" "inp" 2 6 4 false 2
    (by decide) (fun _ => by decide) (by decide) { witnessInitState with mem := mMut }
  obtain ⟨F₀, ⟨hL₀⟩⟩ := hs₁.launch_exists
  refine ⟨⟨F₀, ⟨hL₀⟩, ?_⟩, hs₂.launch_exists, fun F₁ F₂ hL₁ hL₂ => ?_⟩
  · exact hs₁.frame F₀ hL₀ "out" 12 (fun idx ⟨_, n, hn, ho⟩ => by
      have hp0 : idx.toPids 0 < 2 := by
        simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (idx ⟨0, by decide⟩).isLt
      simp only [Bool.false_eq_true, ↓reduceIte] at hn
      omega)
  · let idx0 : GridIndex ⟨[2]⟩ := fun ax =>
      ⟨0, by cases ax with | mk v hv => cases v with | zero => simp [Grid.dim] | succ _ => simp [Grid.rank] at hv⟩
    have hP0 : idx0.toPids 0 = 0 := by simp [idx0, GridIndex.toPids, Grid.rank]
    have hAg0 : ∀ r o, fgFwdInnerRead "inp" 6 4 false (idx0.toPids 0) (r, o) →
        mMut r o = witnessInitState.mem r o := by
      intro r o hr
      rw [hP0] at hr
      rcases hr with ⟨rfl, n, hn, ho⟩
      simp only [Bool.false_eq_true, ↓reduceIte] at hn
      simp only [mMut]
      rw [if_neg (fun hBad => by
        rcases hBad with ⟨_, h⟩ | ⟨h, _⟩
        · omega
        · exact absurd h (by decide))]
    refine ⟨hs₁.merged_read_locality mMut F₁ F₂ hL₁ hL₂ idx0 hAg0 "out" 0 ?_,
            hs₁.merged_read_locality mMut F₁ F₂ hL₁ hL₂ idx0 hAg0 "out" 5 ?_⟩
    · rw [hP0]; exact ⟨rfl, 0, by decide, by decide⟩
    · rw [hP0]; exact ⟨rfl, 5, by decide, by decide⟩

/-- Zero-binder concrete witness for `softmax_reducev` (`FPValue.typedKernel .fp32`,
`batch = 2`, `heads = 2`, `BLOCK_DMODEL = 4`, `BLOCK_N = 2`, `stride_obs = 8`, `stride_oh = 4`,
`stride_od = 1`): an ordinary whole-grid launch exists, and exterior output cell `("Out", 16)` plus
read-only input/metadata cells `("Logics", 0)` and `("B_Seqlen", 0)` are preserved untouched. -/
theorem witness_softmax_reducev_launch_and_frame :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary
      (SoftmaxReduceVNegInfChecked.FPValue.typedKernel .fp32
        "Logics" "V" "Out" "B_Loc" "B_Start_Loc" "B_Seqlen"
        4 4 1 16 4 1 8 4 1 4 1 4 2 0).toAlgKernel
      ⟨[2, 2]⟩ witnessInitState F) ∧
      F.mem "Out" 16 = witnessInitState.mem "Out" 16 ∧
      F.mem "Logics" 0 = witnessInitState.mem "Logics" 0 ∧
      F.mem "B_Seqlen" 0 = witnessInitState.mem "B_Seqlen" 0 := by
  have hs := softmax_reducev_structural "Logics" "V" "Out" "B_Loc" "B_Start_Loc" "B_Seqlen"
    4 4 1 16 4 1 8 4 1 4 1 4 2 2 2 0 (by decide)
    (by decide) (by decide) (by decide) witnessInitState
  obtain ⟨F, ⟨hLaunch⟩⟩ := hs.launch_exists
  refine ⟨F, ⟨hLaunch⟩, ?_, ?_, ?_⟩
  · exact hs.frame F hLaunch "Out" 16 (fun idx ⟨_, d, hd, ho⟩ => by
      have hb : idx.toPids 0 < 2 := by
        simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (idx ⟨0, by decide⟩).isLt
      have hh : idx.toPids 1 < 2 := by
        simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (idx ⟨1, by decide⟩).isLt
      omega)
  · exact hs.frame F hLaunch "Logics" 0 (fun _ ⟨hr, _⟩ => absurd hr (by decide))
  · exact hs.frame F hLaunch "B_Seqlen" 0 (fun _ ⟨hr, _⟩ => absurd hr (by decide))


/-- Zero-binder concrete witness for `token_softmax_bloom` on the shared original
`TokenSoftmaxLlama.Strided.sourceKernel` (`.fp32`, `batch = 2`, `heads = 2`, `BLOCK_SIZE = 4`,
`B_Start_Loc = [0, 2]`, `B_Seqlen = [2, 2]`, `stride_prob_h = 4`, `stride_prob_bs = 1`):
discharges `tokenSoftmaxLayout` arithmetically, exhibits ordinary whole-grid launch existence,
in-bounds containment `< 8`, and exterior preservation on `("Prob_Out", 8)`. -/
theorem witness_token_softmax_bloom_original_launch_and_bounds :
    let mMeta : RegionName → Nat → MemCell := fun r o =>
      if r = "B_Start_Loc" then
        if o = 0 then MemCell.of .int 0 else if o = 1 then MemCell.of .int 2 else MemCell.of .int 0
      else if r = "B_Seqlen" then
        if o = 0 ∨ o = 1 then MemCell.of .int 2 else MemCell.of .int 0
      else witnessInitState.mem r o
    let sMeta : BlockState := { witnessInitState with mem := mMeta }
    let kn := (VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided.sourceKernel .fp32
      "Logics" ⟨"B_Start_Loc"⟩ ⟨"B_Seqlen"⟩ "Prob_Out" 1 1 4 1 4 1 4).toAlgKernel
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary kn ⟨[2, 2]⟩ sMeta F) ∧
      F.mem "Prob_Out" 8 = sMeta.mem "Prob_Out" 8) ∧
    (∀ (idx : GridIndex ⟨[2, 2]⟩) r o,
      tokenSoftmaxOwn "Prob_Out" ⟨"B_Start_Loc"⟩ ⟨"B_Seqlen"⟩ 1 1 4 1 4 sMeta.mem (idx.toPids 0) (idx.toPids 1) (r, o) →
      o < regionAlloc "Prob_Out" 8 r) := by
  intro mMeta sMeta kn
  have hStart0 : readIntCell sMeta.mem "B_Start_Loc" 0 = 0 := by
    simp [sMeta, mMeta, readIntCell, MemCell.readAs, MemCell.of]
  have hStart1 : readIntCell sMeta.mem "B_Start_Loc" 1 = 2 := by
    simp [sMeta, mMeta, readIntCell, MemCell.readAs, MemCell.of]
  have hLen0 : readIntCell sMeta.mem "B_Seqlen" 0 = 2 := by
    simp [sMeta, mMeta, readIntCell, MemCell.readAs, MemCell.of]
  have hLen1 : readIntCell sMeta.mem "B_Seqlen" 1 = 2 := by
    simp [sMeta, mMeta, readIntCell, MemCell.readAs, MemCell.of]
  have hLay : tokenSoftmaxLayout ⟨"B_Start_Loc"⟩ ⟨"B_Seqlen"⟩ 1 1 4 1 2 sMeta.mem := by
    refine ⟨by decide, ?_, ?_, ?_⟩
    · intro b hb
      have hb01 : b = 0 ∨ b = 1 := by omega
      rcases hb01 with rfl | rfl <;> simp [Region.cast, hStart0, hStart1]
    · intro b₁ b₂ hb₁ hb₂ hne
      have h1 : b₁ = 0 ∨ b₁ = 1 := by omega
      have h2 : b₂ = 0 ∨ b₂ = 1 := by omega
      rcases h1 with rfl | rfl <;> rcases h2 with rfl | rfl
      · exact absurd rfl hne
      · left; simp [Region.cast, hStart0, hStart1, hLen0]
      · right; simp [Region.cast, hStart0, hStart1, hLen0]
      · exact absurd rfl hne
    · intro b hb
      have hb01 : b = 0 ∨ b = 1 := by omega
      rcases hb01 with rfl | rfl <;> simp [Region.cast, hStart0, hStart1, hLen0, hLen1]
  have hs := token_softmax_bloom_structural .fp32 "Logics" ⟨"B_Start_Loc"⟩ ⟨"B_Seqlen"⟩ "Prob_Out"
    1 1 4 1 4 1 4 2 2 (by decide) sMeta hLay
  obtain ⟨F, ⟨hLaunch⟩⟩ := hs.launch_exists
  refine ⟨⟨F, ⟨hLaunch⟩, ?_⟩, hs.in_bounds⟩
  exact hs.frame F hLaunch "Prob_Out" 8 (fun idx hOwn => by
    have hLt := hs.in_bounds idx "Prob_Out" 8 hOwn
    simp [regionAlloc] at hLt)

/-- Zero-binder concrete witness for `chunk_cumsum_vector` (`B = 1`, `H = 2`, `T = 2`, `S = 4`,
contiguous strides `(16, 8, 4, 1)`, `BT = 2`, grid `(1, 2)`): discharges output-stride arithmetic
without self-premises, exhibits launch existence, in-bounds containment `< 16`, and exterior
preservation on `("z", 16)`. -/
theorem witness_chunk_cumsum_vector_launch_and_bounds :
    let hCall : VeriTile.Bench.Repairs.ChunkCumsumVector.Call :=
      { B := 1, H := 2, T := 2, S := 4, input := "s", output := "z",
        inputStrides := ⟨16, 8, 4, 1⟩, outputStrides := ⟨16, 8, 4, 1⟩ }
    let cfg : VeriTile.Bench.Repairs.ChunkCumsumVector.Config := ⟨2, 4⟩
    let kn := (VeriTile.Bench.Repairs.ChunkCumsumVector.Kernels.sourceKernel hCall cfg).toAlgKernel
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary kn ⟨[1, 2]⟩ witnessInitState F) ∧
      F.mem "z" 16 = witnessInitState.mem "z" 16) ∧
    (∀ (idx : GridIndex ⟨[1, 2]⟩) r o,
      chunkCumsumVectorOwn hCall (idx.toPids 0) (idx.toPids 1) (r, o) →
      o < regionAlloc "z" 16 r) := by
  intro hCall cfg kn
  have hs := chunk_cumsum_vector_structural hCall cfg 1 2
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) witnessInitState
  obtain ⟨F, ⟨hLaunch⟩⟩ := hs.launch_exists
  refine ⟨⟨F, ⟨hLaunch⟩, ?_⟩, hs.in_bounds⟩
  exact hs.frame F hLaunch "z" 16 (fun idx hOwn => by
    have hLt := hs.in_bounds idx "z" 16 hOwn
    simp [regionAlloc, hCall] at hLt)

end ConcreteWitnesses

/-! ### Section 13: Axiom and Trust-Assumption Audits -/

#axiomsClean GridStructural.ofProgram
#axiomsClean GridStructuralIndirect.ofProgram
#axiomsClean kldiv_compute_toAlgorithm_ok
#axiomsClean kldiv_compute_commuted_toAlgorithm_ok
#axiomsClean kldiv_compute_structural
#axiomsClean kldiv_ops_forward_toAlgorithm_ok
#axiomsClean kldiv_ops_backward_toAlgorithm_ok
#axiomsClean kldiv_ops_forward_structural
#axiomsClean kldiv_ops_backward_structural
#axiomsClean kldiv_triton_forward_toAlgorithm_ok
#axiomsClean kldiv_triton_backward_toAlgorithm_ok
#axiomsClean kldiv_triton_forward_structural
#axiomsClean kldiv_triton_backward_structural
#axiomsClean spinning_lock_reduction_refusal_outside_compute_kernel
#axiomsClean spinning_lock_reduction_partial_addr_disjoint
#axiomsClean token_softmax_llama_toAlgorithm_ok
#axiomsClean token_softmax_bloom_toAlgorithm_ok
#axiomsClean token_softmax_llama_structural
#axiomsClean token_softmax_bloom_structural
#axiomsClean softmax_reducev_toAlgorithm_ok
#axiomsClean softmax_reducev_structural
#axiomsClean chunk_cumsum_vector_toAlgorithm_ok
#axiomsClean chunk_cumsum_vector_structural
#axiomsClean reversed_cumsum_toAlgorithm_ok
#axiomsClean reversed_cumsum_structural
#axiomsClean decay_cumsum_forward_toAlgorithm_ok
#axiomsClean decay_cumsum_prepare_toAlgorithm_ok
#axiomsClean decay_cumsum_backward_toAlgorithm_ok
#axiomsClean decay_cumsum_forward_structural
#axiomsClean decay_cumsum_prepare_structural
#axiomsClean decay_cumsum_backward_structural
#axiomsClean softmax_flaggems_forward_noninner_toAlgorithm_ok
#axiomsClean softmax_flaggems_forward_inner_toAlgorithm_ok
#axiomsClean softmax_flaggems_backward_noninner_toAlgorithm_ok
#axiomsClean softmax_flaggems_backward_inner_toAlgorithm_ok
#axiomsClean softmax_flaggems_forward_noninner_structural
#axiomsClean softmax_flaggems_forward_inner_structural
#axiomsClean softmax_flaggems_backward_noninner_structural
#axiomsClean softmax_flaggems_backward_inner_structural
#axiomsClean witness_kldiv_compute_launch_and_frame
#axiomsClean witness_kldiv_triton_merged_read_locality
#axiomsClean witness_decay_cumsum_launch_and_frame
#axiomsClean witness_softmax_flaggems_merged_read_locality
#axiomsClean witness_softmax_reducev_launch_and_frame
#axiomsClean kldiv_compute_foot_inBounds
#axiomsClean kldiv_ops_forward_foot_inBounds
#axiomsClean kldiv_ops_backward_foot_inBounds
#axiomsClean kldiv_triton_forward_foot_inBounds
#axiomsClean kldiv_triton_backward_foot_inBounds
#axiomsClean token_softmax_foot_inBounds
#axiomsClean token_softmax_bloom_candidate_structural
#axiomsClean softmax_reducev_foot_inBounds
#axiomsClean chunk_cumsum_vector_foot_inBounds
#axiomsClean reversed_cumsum_foot_inBounds
#axiomsClean decay_cumsum_forward_foot_inBounds
#axiomsClean decay_cumsum_prepare_foot_inBounds
#axiomsClean decay_cumsum_backward_foot_inBounds
#axiomsClean softmax_flaggems_forward_noninner_foot_inBounds
#axiomsClean softmax_flaggems_forward_inner_foot_inBounds
#axiomsClean softmax_flaggems_backward_noninner_foot_inBounds
#axiomsClean softmax_flaggems_backward_inner_foot_inBounds
#axiomsClean witness_token_softmax_bloom_original_launch_and_bounds
#axiomsClean witness_chunk_cumsum_vector_launch_and_bounds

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
info: Trust assumptions used by kldiv_compute_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_compute_toAlgorithm_ok

/--
info: Trust assumptions used by kldiv_compute_commuted_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_compute_commuted_toAlgorithm_ok

/--
info: Trust assumptions used by kldiv_compute_structural:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_compute_structural

/--
info: Trust assumptions used by kldiv_ops_forward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_ops_forward_toAlgorithm_ok

/--
info: Trust assumptions used by kldiv_ops_backward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_ops_backward_toAlgorithm_ok

/--
info: Trust assumptions used by kldiv_ops_forward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_ops_forward_structural

/--
info: Trust assumptions used by kldiv_ops_backward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_ops_backward_structural

/--
info: Trust assumptions used by kldiv_triton_forward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_triton_forward_toAlgorithm_ok

/--
info: Trust assumptions used by kldiv_triton_backward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_triton_backward_toAlgorithm_ok

/--
info: Trust assumptions used by kldiv_triton_forward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_triton_forward_structural

/--
info: Trust assumptions used by kldiv_triton_backward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_triton_backward_structural

/--
info: Trust assumptions used by spinning_lock_reduction_refusal_outside_compute_kernel:
  none
-/
#guard_msgs in #print_trust_assumptions spinning_lock_reduction_refusal_outside_compute_kernel

/--
info: Trust assumptions used by spinning_lock_reduction_partial_addr_disjoint:
  none
-/
#guard_msgs in #print_trust_assumptions spinning_lock_reduction_partial_addr_disjoint

/--
info: Trust assumptions used by token_softmax_llama_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions token_softmax_llama_toAlgorithm_ok

/--
info: Trust assumptions used by token_softmax_bloom_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions token_softmax_bloom_toAlgorithm_ok

/--
info: Trust assumptions used by token_softmax_llama_structural:
  none
-/
#guard_msgs in #print_trust_assumptions token_softmax_llama_structural

/--
info: Trust assumptions used by token_softmax_bloom_structural:
  none
-/
#guard_msgs in #print_trust_assumptions token_softmax_bloom_structural

/--
info: Trust assumptions used by softmax_reducev_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_reducev_toAlgorithm_ok

/--
info: Trust assumptions used by softmax_reducev_structural:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_reducev_structural

/--
info: Trust assumptions used by chunk_cumsum_vector_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_cumsum_vector_toAlgorithm_ok

/--
info: Trust assumptions used by chunk_cumsum_vector_structural:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_cumsum_vector_structural

/--
info: Trust assumptions used by reversed_cumsum_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions reversed_cumsum_toAlgorithm_ok

/--
info: Trust assumptions used by reversed_cumsum_structural:
  none
-/
#guard_msgs in #print_trust_assumptions reversed_cumsum_structural

/--
info: Trust assumptions used by decay_cumsum_forward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions decay_cumsum_forward_toAlgorithm_ok

/--
info: Trust assumptions used by decay_cumsum_prepare_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions decay_cumsum_prepare_toAlgorithm_ok

/--
info: Trust assumptions used by decay_cumsum_backward_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions decay_cumsum_backward_toAlgorithm_ok

/--
info: Trust assumptions used by decay_cumsum_forward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions decay_cumsum_forward_structural

/--
info: Trust assumptions used by decay_cumsum_prepare_structural:
  none
-/
#guard_msgs in #print_trust_assumptions decay_cumsum_prepare_structural

/--
info: Trust assumptions used by decay_cumsum_backward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions decay_cumsum_backward_structural

/--
info: Trust assumptions used by softmax_flaggems_forward_noninner_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_forward_noninner_toAlgorithm_ok

/--
info: Trust assumptions used by softmax_flaggems_forward_inner_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_forward_inner_toAlgorithm_ok

/--
info: Trust assumptions used by softmax_flaggems_backward_noninner_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_backward_noninner_toAlgorithm_ok

/--
info: Trust assumptions used by softmax_flaggems_backward_inner_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_backward_inner_toAlgorithm_ok

/--
info: Trust assumptions used by softmax_flaggems_forward_noninner_structural:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_forward_noninner_structural

/--
info: Trust assumptions used by softmax_flaggems_forward_inner_structural:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_forward_inner_structural

/--
info: Trust assumptions used by softmax_flaggems_backward_noninner_structural:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_backward_noninner_structural

/--
info: Trust assumptions used by softmax_flaggems_backward_inner_structural:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_backward_inner_structural

/--
info: Trust assumptions used by witness_kldiv_compute_launch_and_frame:
  none
-/
#guard_msgs in #print_trust_assumptions witness_kldiv_compute_launch_and_frame

/--
info: Trust assumptions used by witness_kldiv_triton_merged_read_locality:
  none
-/
#guard_msgs in #print_trust_assumptions witness_kldiv_triton_merged_read_locality

/--
info: Trust assumptions used by witness_decay_cumsum_launch_and_frame:
  none
-/
#guard_msgs in #print_trust_assumptions witness_decay_cumsum_launch_and_frame

/--
info: Trust assumptions used by witness_softmax_flaggems_merged_read_locality:
  none
-/
#guard_msgs in #print_trust_assumptions witness_softmax_flaggems_merged_read_locality

/--
info: Trust assumptions used by witness_softmax_reducev_launch_and_frame:
  none
-/
#guard_msgs in #print_trust_assumptions witness_softmax_reducev_launch_and_frame

/--
info: Trust assumptions used by kldiv_compute_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_compute_foot_inBounds

/--
info: Trust assumptions used by kldiv_ops_forward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_ops_forward_foot_inBounds

/--
info: Trust assumptions used by kldiv_ops_backward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_ops_backward_foot_inBounds

/--
info: Trust assumptions used by kldiv_triton_forward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_triton_forward_foot_inBounds

/--
info: Trust assumptions used by kldiv_triton_backward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions kldiv_triton_backward_foot_inBounds

/--
info: Trust assumptions used by token_softmax_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions token_softmax_foot_inBounds

/--
info: Trust assumptions used by token_softmax_bloom_candidate_structural:
  none
-/
#guard_msgs in #print_trust_assumptions token_softmax_bloom_candidate_structural

/--
info: Trust assumptions used by softmax_reducev_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_reducev_foot_inBounds

/--
info: Trust assumptions used by chunk_cumsum_vector_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions chunk_cumsum_vector_foot_inBounds

/--
info: Trust assumptions used by reversed_cumsum_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions reversed_cumsum_foot_inBounds

/--
info: Trust assumptions used by decay_cumsum_forward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions decay_cumsum_forward_foot_inBounds

/--
info: Trust assumptions used by decay_cumsum_prepare_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions decay_cumsum_prepare_foot_inBounds

/--
info: Trust assumptions used by decay_cumsum_backward_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions decay_cumsum_backward_foot_inBounds

/--
info: Trust assumptions used by softmax_flaggems_forward_noninner_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_forward_noninner_foot_inBounds

/--
info: Trust assumptions used by softmax_flaggems_forward_inner_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_forward_inner_foot_inBounds

/--
info: Trust assumptions used by softmax_flaggems_backward_noninner_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_backward_noninner_foot_inBounds

/--
info: Trust assumptions used by softmax_flaggems_backward_inner_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions softmax_flaggems_backward_inner_foot_inBounds

/--
info: Trust assumptions used by witness_token_softmax_bloom_original_launch_and_bounds:
  none
-/
#guard_msgs in #print_trust_assumptions witness_token_softmax_bloom_original_launch_and_bounds

/--
info: Trust assumptions used by witness_chunk_cumsum_vector_launch_and_bounds:
  none
-/
#guard_msgs in #print_trust_assumptions witness_chunk_cumsum_vector_launch_and_bounds

end
end VeriTile.Bench.Equiv.Examples.StructuralTail1
