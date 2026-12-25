import bench.tritonbench_g.triton_matmul.Kernels
import bench.tritonbench_g.matmul_triton1.Kernels
import bench.tritonbench_g.matmul_triton2.Kernels
import bench.tritonbench_g.matmul_triton_autotune.Kernels
import bench.tritonbench_g.matmul_persistent_triton.Kernels
import bench.tritonbench_g.matmul_tma.Kernels
import bench.tritonbench_g.matmul_leakyrelu.Kernels
import bench.tritonbench_g.matmul_leakyrelu_fp8.Kernels
import bench.tritonbench_g.int4_matmul.Kernels
import bench.tritonbench_g.dequantize_matmul.Kernels
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.Locality
import VeriTile.Triton.Semantics.Integer
import VeriTile.Triton.Semantics.BlockPtrEval
import VeriTile.Triton.Float.FixedInteger
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Issue #2694 Batch 4: Structural Opaque-FP Proofs for 10 Matmul / Quantized-Matmul Triton Kernels

Proves purely structural properties — **zero floating-point value, rounding, NaN, or tie claims** —
directly on the quoted `ComputeKernel` definitions under `bench/tritonbench_g/<row>/Kernels.lean`
for the 10 matmul / quantized-matmul Triton rows:

1. `triton_matmul` (`TritonMatmul.Repair.Source.rawKernel`)
2. `matmul_triton1` (`MatmulTriton1.Kernel.source`)
3. `matmul_triton2` (`MatmulTriton2.KernelOnly.source`)
4. `matmul_triton_autotune` (`MatmulTritonAutotune.Pasted.originalKernel`)
5. `matmul_persistent_triton` (`MatmulPersistentTritonScalarCast.TypedSource.originalKernel`)
6. `matmul_tma` (`MatmulTma.FPValue.source`)
7. `matmul_leakyrelu` (`MatmulLeakyrelu.Pasted.originalKernel`)
8. `matmul_leakyrelu_fp8` (`MatmulLeakyreluFp8ScalarCast.Pasted.originalKernel`)
9. `int4_matmul` (`Int4Matmul.KernelSource.sourceKernel`; `toAlgorithm?` accepted for all `SPLIT_K`,
   `GridStructural` ordinary disjoint-write contract proved for `SPLIT_K = 1`; for `SPLIT_K = S ≥ 2`
   the `tl.atomic_add` path is covered by `int4_matmul_splitK_structural`, see Section 11)
10. `dequantize_matmul` (`DequantizeMatmul.TypedSource.dequantizeKernel`)

For every kernel, `*_structural` + `*_foot_inBounds` establish:
1. **Ordinary whole-grid launch existence**: `∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)`.
2. **Pairwise cross-program write-disjointness (no self-premises)**: distinct grid programs own
   pairwise disjoint `WriteFootprint`s, derived arithmetically from `Valid2DStrides` stride
   inequalities (`(0 < sn ∧ N * sn ≤ sm) ∨ (0 < sm ∧ M * sm ≤ sn)`) with zero address-injectivity
   or disjointness self-premises.
3. **Whole-grid write frame**: every ordinary launch preserves every cell outside `⋃ idx, own idx`.
4. **Tight per-program read locality (opaque FP payload)**: in any two ordinary launches whose
   initial memories agree on `readDom idx`, every cell in `own idx` receives the exact same final
   cell, while leaving floating-point values completely opaque.
5. **Active-footprint in-bounds writes (`*_foot_inBounds`)**: every cell written by any active
   grid program targets the output region at an offset strictly below the wrapper-allocated 2D
   strided tensor extent `stride2DExtent M N sm sn := max (M * sm) (N * sn)`.

### Scope and Modeling Notes
- **Region separation**: input and output tensors are modeled as separate `RegionName` pointers
  (`a_ptr`, `b_ptr`, `c_ptr`, etc.); `matmul_persistent_triton` additionally requires `c_ptr ≠ a_ptr`
  and `c_ptr ≠ b_ptr` so later SM tiles do not overwrite earlier SM inputs.
- **Profile / dtype scope**:
  - `triton_matmul`, `matmul_triton_autotune`, `matmul_leakyrelu`: polymorphic over `FloatDType`
    (and all `ACTIVATION : String` branches where present).
  - `matmul_persistent_triton`: both `.fp16` and `.f8e4` storage profiles for any `gridSMs ≤ numSMs`.
  - `matmul_tma`: both `half = true` (`.fp16`) and `half = false` (`.fp32`) outputs on the quoted
    single-block `⟨[1, 1]⟩` TMA kernel under `p.blockRows ≤ p.rows` and `p.blockColumns ≤ p.columns`.
  - `matmul_triton1`, `matmul_triton2`: `ValidU64 p` bounds prevent 64-bit unsigned index wraparound.
  - `int4_matmul`: `toAlgorithm?` proved for all `SPLIT_K`; ordinary disjoint-write `GridStructural`
    proved for `SPLIT_K = 1` with `8 ∣ BK`. For `SPLIT_K = S ≥ 2` (Section 11) the `S` split programs
    of one tile add into the same output cells through `tl.atomic_add`, so there is no disjointness
    claim. Instead each program is an atomic update of its masked tile by a finite contribution read
    from its own K-slice (`(kc / BK) % S = sp`); with `c_ptr` distinct from the four input regions,
    these updates commute, and a program-granularity sequential launch (`seqLaunch`) gives the same
    memory in every program order. Lane-level interleaving of atomics across programs is not
    modelled beyond this program-level serialization. -/

namespace VeriTile.Bench.Equiv.Examples.StructuralMatmul1

open VeriTile.Triton

noncomputable section
set_option maxHeartbeats 2000000

/-! ## Section 0: Opaque-FP Structural Engine -/

/-- Structural whole-grid contract for a projected Triton kernel `k` over grid `g` with
per-program owned output footprint `own` and tight per-program input read domain `readDom`.
Makes zero claims about the numerical value stored in any floating-point cell. -/
structure GridStructural (k : Kernel) (g : Grid)
    (own readDom : GridIndex g → WriteFootprint) (s : BlockState) : Prop where
  /-- An ordinary disjoint-write whole-grid launch exists. -/
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)
  /-- Distinct grid programs own pairwise disjoint output footprints. -/
  disjoint : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
    WriteFootprint.disjoint (own idx₁) (own idx₂)
  /-- Every ordinary launch preserves every cell outside the union of active owned outputs. -/
  frame : ∀ F, Kernel.GridLaunchedOrdinary k g s F →
    ∀ r o, (∀ idx, ¬ own idx (r, o)) → F.mem r o = s.mem r o
  /-- Every ordinary launch's output in `own idx` depends only on initial memory inside `readDom idx`. -/
  read_locality : ∀ m F₁ F₂,
    Kernel.GridLaunchedOrdinary k g s F₁ →
    Kernel.GridLaunchedOrdinary k g { s with mem := m } F₂ →
    ∀ idx, (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      ∀ r o, own idx (r, o) → F₂.mem r o = F₁.mem r o

/-- Single-program structural contract: execution succeeds, writes stay inside `own`, and
any alternative memory agreeing on `readDom` produces the identical final cell on `own`. -/
def ProgramStructural (k : Kernel) (own readDom : WriteFootprint) (s : BlockState) : Prop :=
  ∃ F, exec k s = some F ∧
    BlockState.WriteWithin own s F ∧
    ∀ m, (∀ r o, readDom (r, o) → m r o = s.mem r o) →
      ∃ F', exec k { s with mem := m } = some F' ∧
        ∀ r o, own (r, o) → F'.mem r o = F.mem r o

/-- Master grid-lifting theorem: per-program `ProgramStructural` plus pairwise footprint
disjointness yields the full whole-grid `GridStructural` contract. -/
theorem GridStructural.ofProgram {k : Kernel} {g : Grid}
    {own readDom : GridIndex g → WriteFootprint} {s : BlockState}
    (hProg : ∀ (st : BlockState) (idx : GridIndex g),
      st.regs = s.regs → st.undef = s.undef →
      ProgramStructural k (own idx) (readDom idx) (st.withGridIndex idx))
    (hDisj : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
      WriteFootprint.disjoint (own idx₁) (own idx₂)) :
    GridStructural k g own readDom s := by
  have hBase : ∀ idx : GridIndex g, ProgramStructural k (own idx) (readDom idx) (s.withGridIndex idx) :=
    fun idx => hProg s idx rfl rfl
  let frames : Kernel.GridFrames k g s := fun idx =>
    { final := (hBase idx).choose
      writes := own idx
      h_exec := (hBase idx).choose_spec.1
      h_writeWithin := fun r o hnot => (hBase idx).choose_spec.2.1 r o hnot }
  have hFramesDisj : Kernel.GridWritesDisjoint frames := hDisj
  have hObserve : ∀ (st : BlockState) (hregs : st.regs = s.regs) (hundef : st.undef = s.undef)
      (F : BlockState) (hL : Kernel.GridLaunchedOrdinary k g st F)
      (idx : GridIndex g) (r : RegionName) (o : Nat),
      own idx (r, o) →
      F.mem r o = (hProg st idx hregs hundef).choose.mem r o := by
    intro st hregs hundef F hL idx r o hown
    have hExecIdx : exec k (st.withGridIndex idx) = some (hProg st idx hregs hundef).choose :=
      (hProg st idx hregs hundef).choose_spec.1
    have hEqFinal : (hL.frames idx).final = (hProg st idx hregs hundef).choose :=
      Option.some.inj ((hL.frames idx).h_exec.symm.trans hExecIdx)
    by_cases hw : (hL.frames idx).writes (r, o)
    · rw [hL.observeOrdinaryCell idx r o hw, hEqFinal]
    · have hInit : st.mem r o = (hProg st idx hregs hundef).choose.mem r o := by
        rw [← hEqFinal]
        exact (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hL.frames idx) r o hw).symm
      by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
      · obtain ⟨j, hj⟩ := hfp
        have hji : j ≠ idx := fun heq => hw (heq ▸ hj)
        have hExecJ := (hProg st j hregs hundef).choose_spec.1
        have hFrameJ := (hProg st j hregs hundef).choose_spec.2.1
        have hEqJ : (hL.frames j).final = (hProg st j hregs hundef).choose :=
          Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
        have hNotOwnJ : ¬ own j (r, o) := fun hownJ => hDisj j idx hji (r, o) hownJ hown
        rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o hNotOwnJ,
            BlockState.withGridIndex_mem, hInit]
      · rw [hL.observeUnwrittenCell r o hfp, hInit]
  refine ⟨⟨Kernel.mergeFrames g s frames, ⟨⟨frames, hFramesDisj, rfl⟩⟩⟩, hDisj, ?_, ?_⟩
  · intro F hL r o hall
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨j, hj⟩ := hfp
      have hExecJ := (hBase j).choose_spec.1
      have hFrameJ := (hBase j).choose_spec.2.1
      have hEqJ : (hL.frames j).final = (hBase j).choose :=
        Option.some.inj ((hL.frames j).h_exec.symm.trans hExecJ)
      rw [hL.observeOrdinaryCell j r o hj, hEqJ, ← hFrameJ r o (hall j),
          BlockState.withGridIndex_mem]
    · exact hL.observeUnwrittenCell r o hfp
  · intro m F₁ F₂ hL₁ hL₂ idx hAgree r o hown
    rw [hObserve { s with mem := m } rfl rfl F₂ hL₂ idx r o hown,
        hObserve s rfl rfl F₁ hL₁ idx r o hown]
    have hLoc := (hProg s idx rfl rfl).choose_spec.2.2 m (by simpa using hAgree)
    obtain ⟨F', hExec', hEq'⟩ := hLoc
    have hSameSt : ({ s with mem := m } : BlockState).withGridIndex idx =
        { s.withGridIndex idx with mem := m } := rfl
    have hExec2 : exec k ({ s.withGridIndex idx with mem := m }) =
        some (hProg { s with mem := m } idx rfl rfl).choose := by
      rw [← hSameSt]
      exact (hProg { s with mem := m } idx rfl rfl).choose_spec.1
    have hF' : (hProg { s with mem := m } idx rfl rfl).choose = F' :=
      Option.some.inj (hExec2.symm.trans hExec')
    rw [hF']
    exact hEq' r o hown

/-! ### Grid indexing, ceiling division, 2D layout, and grouped-matmul swizzle helpers -/

/-- Ceiling division `⌈a / b⌉` matching `triton.cdiv`. -/
def cdiv (a b : Nat) : Nat := (a + b - 1) / b

/-- Pure arithmetic stride inequality for a non-overlapping `M × N` 2D tensor with strides
`(sm, sn)`: either row-major strided (`0 < sn ∧ N * sn ≤ sm`) or column-major strided
(`0 < sm ∧ M * sm ≤ sn`). Contains no address-injectivity or disjointness self-premise. -/
def Valid2DStrides (M N sm sn : Nat) : Prop :=
  (0 < sn ∧ N * sn ≤ sm) ∨ (0 < sm ∧ M * sm ≤ sn)

/-- Wrapper-allocated linear element extent of an `M × N` 2D tensor with strides `(sm, sn)`:
`max (M * sm) (N * sn)` (equals `M * N` for contiguous row-major `(N, 1)` or column-major `(1, M)`
when `0 < M, N`). -/
def stride2DExtent (M N sm sn : Nat) : Nat := max (M * sm) (N * sn)

/-- Internal abbreviation for 2D address injectivity, always derived from `Valid2DStrides`. -/
private def Layout2DInjective (M N sm sn : Nat) : Prop :=
  ∀ r₁ c₁ r₂ c₂, r₁ < M → c₁ < N → r₂ < M → c₂ < N →
    r₁ * sm + c₁ * sn = r₂ * sm + c₂ * sn → r₁ = r₂ ∧ c₁ = c₂

/-- Contiguous row-major strides `(N, 1)` satisfy `Valid2DStrides M N N 1`. -/
theorem Valid2DStrides.rowMajor (M N : Nat) : Valid2DStrides M N N 1 :=
  Or.inl ⟨Nat.zero_lt_one, by simp⟩

/-- Contiguous column-major strides `(1, M)` satisfy `Valid2DStrides M N 1 M`. -/
theorem Valid2DStrides.colMajor (M N : Nat) : Valid2DStrides M N 1 M :=
  Or.inr ⟨Nat.zero_lt_one, by simp⟩

/-- Arithmetic derivation of 2D address injectivity from `Valid2DStrides`. -/
theorem Valid2DStrides.injective {M N sm sn : Nat} (h : Valid2DStrides M N sm sn)
    {r₁ c₁ r₂ c₂ : Nat} (hr₁ : r₁ < M) (hc₁ : c₁ < N) (hr₂ : r₂ < M) (hc₂ : c₂ < N)
    (heq : r₁ * sm + c₁ * sn = r₂ * sm + c₂ * sn) :
    r₁ = r₂ ∧ c₁ = c₂ := by
  rcases h with ⟨hsn, hle⟩ | ⟨hsm, hle⟩
  · have hlt₁ : c₁ * sn < sm := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc₁ hsn) hle
    have hlt₂ : c₂ * sn < sm := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc₂ hsn) hle
    have hr : r₁ = r₂ := by
      by_contra hne
      rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
      · have hstep : (r₁ + 1) * sm ≤ r₂ * sm := Nat.mul_le_mul_right sm hlt
        rw [Nat.add_mul, Nat.one_mul] at hstep; omega
      · have hstep : (r₂ + 1) * sm ≤ r₁ * sm := Nat.mul_le_mul_right sm hgt
        rw [Nat.add_mul, Nat.one_mul] at hstep; omega
    subst hr
    have hcMul : c₁ * sn = c₂ * sn := by omega
    exact ⟨rfl, Nat.eq_of_mul_eq_mul_right hsn hcMul⟩
  · have hlt₁ : r₁ * sm < sn := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hr₁ hsm) hle
    have hlt₂ : r₂ * sm < sn := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hr₂ hsm) hle
    have hc : c₁ = c₂ := by
      by_contra hne
      rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
      · have hstep : (c₁ + 1) * sn ≤ c₂ * sn := Nat.mul_le_mul_right sn hlt
        rw [Nat.add_mul, Nat.one_mul] at hstep; omega
      · have hstep : (c₂ + 1) * sn ≤ c₁ * sn := Nat.mul_le_mul_right sn hgt
        rw [Nat.add_mul, Nat.one_mul] at hstep; omega
    subst hc
    have hrMul : r₁ * sm = r₂ * sm := by omega
    exact ⟨Nat.eq_of_mul_eq_mul_right hsm hrMul, rfl⟩

/-- Arithmetic derivation of linear offset in-boundsness from `Valid2DStrides`. -/
theorem Valid2DStrides.offset_lt {M N sm sn : Nat} (h : Valid2DStrides M N sm sn)
    {r c : Nat} (hr : r < M) (hc : c < N) :
    r * sm + c * sn < stride2DExtent M N sm sn := by
  unfold stride2DExtent
  rcases h with ⟨hsn, hle⟩ | ⟨hsm, hle⟩
  · have h1 : c * sn < sm := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc hsn) hle
    have h2 : (r + 1) * sm ≤ M * sm := Nat.mul_le_mul_right sm hr
    rw [Nat.add_mul, Nat.one_mul] at h2
    exact Nat.lt_of_lt_of_le (by omega) (Nat.le_max_left _ _)
  · have h1 : r * sm < sn := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hr hsm) hle
    have h2 : (c + 1) * sn ≤ N * sn := Nat.mul_le_mul_right sn hc
    rw [Nat.add_mul, Nat.one_mul] at h2
    exact Nat.lt_of_lt_of_le (by omega) (Nat.le_max_right _ _)

private theorem Valid2DStrides.toLayout {M N sm sn : Nat} (h : Valid2DStrides M N sm sn) :
    Layout2DInjective M N sm sn :=
  fun _ _ _ _ hr₁ hc₁ hr₂ hc₂ heq => h.injective hr₁ hc₁ hr₂ hc₂ heq

private theorem grid1_ext {n : Nat} {i₁ i₂ : GridIndex ⟨[n]⟩}
    (h : i₁.toPids 0 = i₂.toPids 0) : i₁ = i₂ := by
  funext ax
  have hlt : ax.val < 1 := ax.isLt
  have hax : ax = ⟨0, Nat.lt_succ_self 0⟩ := by
    apply Fin.ext; change ax.val = 0; omega
  subst hax
  exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h)

private theorem grid1_pid0_lt {n : Nat} (i : GridIndex ⟨[n]⟩) : i.toPids 0 < n := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨0, Nat.lt_succ_self 0⟩).isLt

private theorem grid2_ext {n₀ n₁ : Nat} {i₁ i₂ : GridIndex ⟨[n₀, n₁]⟩}
    (h₀ : i₁.toPids 0 = i₂.toPids 0) (h₁ : i₁.toPids 1 = i₂.toPids 1) : i₁ = i₂ := by
  funext ax
  match ax with
  | ⟨0, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₀)
  | ⟨1, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₁)

private theorem grid2_pid0_lt {n₀ n₁ : Nat} (i : GridIndex ⟨[n₀, n₁]⟩) : i.toPids 0 < n₀ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨0, Nat.zero_lt_succ 1⟩).isLt

private theorem grid2_pid1_lt {n₀ n₁ : Nat} (i : GridIndex ⟨[n₀, n₁]⟩) : i.toPids 1 < n₁ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨1, Nat.lt_succ_self 1⟩).isLt

private theorem grid2_one_eq (i₁ i₂ : GridIndex ⟨[1, 1]⟩) : i₁ = i₂ := by
  have h0a := grid2_pid0_lt i₁; have h0b := grid2_pid0_lt i₂
  have h1a := grid2_pid1_lt i₁; have h1b := grid2_pid1_lt i₂
  exact grid2_ext (by omega) (by omega)

private theorem cdiv_pos {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < cdiv a b := by
  unfold cdiv
  exact Nat.div_pos (by omega) hb

private theorem cdiv_eq_div_add_rem {a b : Nat} (hb : 0 < b) :
    cdiv a b = a / b + if a % b ≠ 0 then 1 else 0 := by
  unfold cdiv
  have hdm : b * (a / b) + a % b = a := Nat.div_add_mod a b
  have hmlt : a % b < b := Nat.mod_lt a hb
  by_cases hmod : a % b = 0
  · simp only [hmod, ne_eq, not_true_eq_false, ↓reduceIte, Nat.add_zero]
    by_cases ha : a = 0
    · subst ha; simp [Nat.div_eq_of_lt (show b - 1 < b by omega)]
    · have hmul : b * (a / b) = a := by omega
      have heq : a + b - 1 = b * (a / b) + (b - 1) := by omega
      rw [heq, Nat.mul_add_div hb, Nat.div_eq_of_lt (show b - 1 < b by omega), Nat.add_zero]
  · simp only [hmod, ne_eq, not_false_eq_true, ↓reduceIte]
    have h1 : a + b - 1 = b * (a / b + 1) + (a % b - 1) := by
      rw [Nat.mul_add, Nat.mul_one]
      omega
    have h2 : a % b - 1 < b := by omega
    rw [h1, Nat.mul_add_div hb, Nat.div_eq_of_lt h2, Nat.add_zero]

/-- Block-coordinate equality from tile-local coordinates `p₁ * B + i₁ = p₂ * B + i₂`. -/
private theorem block_coord_inj {p₁ p₂ i₁ i₂ B : Nat}
    (hi₁ : i₁ < B) (hi₂ : i₂ < B)
    (heq : p₁ * B + i₁ = p₂ * B + i₂) : p₁ = p₂ ∧ i₁ = i₂ := by
  have hp : p₁ = p₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (p₁ + 1) * B ≤ p₂ * B := Nat.mul_le_mul_right B hlt
      nlinarith
    · have : (p₂ + 1) * B ≤ p₁ * B := Nat.mul_le_mul_right B hgt
      nlinarith
  exact ⟨hp, by subst hp; omega⟩

/-! ### Grouped matmul 2D swizzle (both `pid % group_size_m` and `(pid % num_pid_in_group) % group_size_m`) -/

/-- Row tile index under `pid_m = first_pid_m + (pid % group_size_m)`. -/
def swizzleM1 (numM numN G pid : Nat) : Nat :=
  let numInGroup := G * numN
  let groupId := pid / numInGroup
  let firstM := groupId * G
  let groupM := min (numM - firstM) G
  firstM + pid % groupM

/-- Row tile index under `pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)`. -/
def swizzleM2 (numM numN G pid : Nat) : Nat :=
  let numInGroup := G * numN
  let groupId := pid / numInGroup
  let firstM := groupId * G
  let groupM := min (numM - firstM) G
  firstM + (pid % numInGroup) % groupM

/-- Column tile index shared by both grouped matmul schedules. -/
def swizzleN (numM numN G pid : Nat) : Nat :=
  let numInGroup := G * numN
  let groupId := pid / numInGroup
  let firstM := groupId * G
  let groupM := min (numM - firstM) G
  (pid % numInGroup) / groupM

private theorem swizzle_group_bounds {numM numN G pid : Nat}
    (hN : 0 < numN) (hG : 0 < G) (hpid : pid < numM * numN) :
    let numInGroup := G * numN
    let groupId := pid / numInGroup
    let firstM := groupId * G
    let groupM := min (numM - firstM) G
    0 < numInGroup ∧ firstM < numM ∧ 0 < groupM ∧
    pid % numInGroup < groupM * numN := by
  intro numInGroup groupId firstM groupM
  have hP : 0 < numInGroup := Nat.mul_pos hG hN
  have hdm : numInGroup * groupId + pid % numInGroup = pid := Nat.div_add_mod pid numInGroup
  have hmlt : pid % numInGroup < numInGroup := Nat.mod_lt pid hP
  have hfirst : firstM < numM := by
    by_contra hge
    have h1 : numM ≤ groupId * G := Nat.le_of_not_lt hge
    have h2 : numM * numN ≤ (groupId * G) * numN := Nat.mul_le_mul_right numN h1
    have h3 : (groupId * G) * numN = numInGroup * groupId := by
      show (groupId * G) * numN = (G * numN) * groupId; ring
    omega
  have hgm : 0 < groupM := by
    show 0 < min (numM - firstM) G
    exact Nat.lt_min.mpr ⟨by omega, hG⟩
  have hrem : pid % numInGroup < groupM * numN := by
    by_cases hle : G ≤ numM - firstM
    · have hmin : groupM = G := Nat.min_eq_right hle
      rw [hmin]
      exact hmlt
    · have hmin : groupM = numM - firstM := Nat.min_eq_left (Nat.le_of_not_ge hle)
      rw [hmin]
      have hmul : (numM - firstM) * numN = numM * numN - firstM * numN :=
        Nat.sub_mul numM firstM numN
      have hfm : firstM * numN = numInGroup * groupId := by
        show (groupId * G) * numN = (G * numN) * groupId; ring
      have hle2 : firstM * numN ≤ numM * numN :=
        Nat.mul_le_mul_right numN (Nat.le_of_lt hfirst)
      omega
  exact ⟨hP, hfirst, hgm, hrem⟩

private theorem mod_add_cancel {C r₁ r₂ g : Nat} (hg : 0 < g)
    (hr₁ : r₁ < g) (hr₂ : r₂ < g) (h : (C + r₁) % g = (C + r₂) % g) : r₁ = r₂ := by
  have h1 : (C + r₁) % g = (C % g + r₁) % g := by
    rw [Nat.add_mod, Nat.mod_eq_of_lt hr₁]
  have h2 : (C + r₂) % g = (C % g + r₂) % g := by
    rw [Nat.add_mod, Nat.mod_eq_of_lt hr₂]
  rw [h1, h2] at h
  have hc := Nat.mod_lt C hg
  by_cases ha : C % g + r₁ < g <;> by_cases hb : C % g + r₂ < g
  · rw [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at h; omega
  · have ha' : (C % g + r₁) % g = C % g + r₁ := Nat.mod_eq_of_lt ha
    have hb' : (C % g + r₂) % g = C % g + r₂ - g := by
      rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    rw [ha', hb'] at h; omega
  · have ha' : (C % g + r₁) % g = C % g + r₁ - g := by
      rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    have hb' : (C % g + r₂) % g = C % g + r₂ := Nat.mod_eq_of_lt hb
    rw [ha', hb'] at h; omega
  · have ha' : (C % g + r₁) % g = C % g + r₁ - g := by
      rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    have hb' : (C % g + r₂) % g = C % g + r₂ - g := by
      rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    rw [ha', hb'] at h; omega

private theorem swizzle1_inj {numM numN G pid₁ pid₂ : Nat}
    (hN : 0 < numN) (hG : 0 < G)
    (hp₁ : pid₁ < numM * numN) (hp₂ : pid₂ < numM * numN)
    (hm : swizzleM1 numM numN G pid₁ = swizzleM1 numM numN G pid₂)
    (hn : swizzleN numM numN G pid₁ = swizzleN numM numN G pid₂) :
    pid₁ = pid₂ := by
  obtain ⟨_, _, hgm₁, _⟩ := swizzle_group_bounds hN hG hp₁
  obtain ⟨_, _, hgm₂, _⟩ := swizzle_group_bounds hN hG hp₂
  set P := G * numN
  set g₁ := pid₁ / P
  set g₂ := pid₂ / P
  set gm₁ := min (numM - g₁ * G) G
  set gm₂ := min (numM - g₂ * G) G
  have hmod₁ : pid₁ % gm₁ < G := Nat.lt_of_lt_of_le (Nat.mod_lt pid₁ hgm₁) (Nat.min_le_right _ _)
  have hmod₂ : pid₂ % gm₂ < G := Nat.lt_of_lt_of_le (Nat.mod_lt pid₂ hgm₂) (Nat.min_le_right _ _)
  have hge : g₁ = g₂ ∧ pid₁ % gm₁ = pid₂ % gm₂ := block_coord_inj hmod₁ hmod₂ hm
  have hgid : g₁ = g₂ := hge.1
  have hgmEq : gm₁ = gm₂ := by simp only [gm₁, gm₂, hgid]
  have hq : (pid₁ % P) / gm₁ = (pid₂ % P) / gm₁ := by
    simpa [swizzleN, P, g₁, g₂, gm₁, gm₂, hgmEq] using hn
  have hr1lt : (pid₁ % P) % gm₁ < gm₁ := Nat.mod_lt _ hgm₁
  have hr2lt : (pid₂ % P) % gm₁ < gm₁ := Nat.mod_lt _ hgm₁
  have hdecomp1 : pid₁ = (P * g₁ + gm₁ * ((pid₁ % P) / gm₁)) + (pid₁ % P) % gm₁ := by
    have h1 : P * g₁ + pid₁ % P = pid₁ := Nat.div_add_mod pid₁ P
    have h2 : gm₁ * ((pid₁ % P) / gm₁) + (pid₁ % P) % gm₁ = pid₁ % P :=
      Nat.div_add_mod (pid₁ % P) gm₁
    omega
  have hdecomp2 : pid₂ = (P * g₁ + gm₁ * ((pid₁ % P) / gm₁)) + (pid₂ % P) % gm₁ := by
    have h1 : P * g₂ + pid₂ % P = pid₂ := Nat.div_add_mod pid₂ P
    have h2 : gm₁ * ((pid₂ % P) / gm₁) + (pid₂ % P) % gm₁ = pid₂ % P :=
      Nat.div_add_mod (pid₂ % P) gm₁
    rw [← hgid] at h1
    rw [← hq] at h2
    omega
  have hmodEq : (P * g₁ + gm₁ * ((pid₁ % P) / gm₁) + (pid₁ % P) % gm₁) % gm₁ =
      (P * g₁ + gm₁ * ((pid₁ % P) / gm₁) + (pid₂ % P) % gm₁) % gm₁ := by
    rw [← hdecomp1, ← hdecomp2]
    simpa [hgmEq] using hge.2
  have hremEq : (pid₁ % P) % gm₁ = (pid₂ % P) % gm₁ :=
    mod_add_cancel hgm₁ hr1lt hr2lt hmodEq
  rw [hdecomp1, hdecomp2, hremEq]

private theorem swizzle2_inj {numM numN G pid₁ pid₂ : Nat}
    (hN : 0 < numN) (hG : 0 < G)
    (hp₁ : pid₁ < numM * numN) (hp₂ : pid₂ < numM * numN)
    (hm : swizzleM2 numM numN G pid₁ = swizzleM2 numM numN G pid₂)
    (hn : swizzleN numM numN G pid₁ = swizzleN numM numN G pid₂) :
    pid₁ = pid₂ := by
  obtain ⟨_, _, hgm₁, _⟩ := swizzle_group_bounds hN hG hp₁
  obtain ⟨_, _, hgm₂, _⟩ := swizzle_group_bounds hN hG hp₂
  set P := G * numN
  set g₁ := pid₁ / P
  set g₂ := pid₂ / P
  set gm₁ := min (numM - g₁ * G) G
  set gm₂ := min (numM - g₂ * G) G
  have hmod₁ : (pid₁ % P) % gm₁ < G :=
    Nat.lt_of_lt_of_le (Nat.mod_lt _ hgm₁) (Nat.min_le_right _ _)
  have hmod₂ : (pid₂ % P) % gm₂ < G :=
    Nat.lt_of_lt_of_le (Nat.mod_lt _ hgm₂) (Nat.min_le_right _ _)
  have hge : g₁ = g₂ ∧ (pid₁ % P) % gm₁ = (pid₂ % P) % gm₂ := block_coord_inj hmod₁ hmod₂ hm
  have hgid : g₁ = g₂ := hge.1
  have hgmEq : gm₁ = gm₂ := by simp only [gm₁, gm₂, hgid]
  have hq : (pid₁ % P) / gm₁ = (pid₂ % P) / gm₁ := by
    simpa [swizzleN, P, g₁, g₂, gm₁, gm₂, hgmEq] using hn
  have hr : (pid₁ % P) % gm₁ = (pid₂ % P) % gm₁ := by simpa [hgmEq] using hge.2
  have hrem : pid₁ % P = pid₂ % P := by
    have h1 : gm₁ * ((pid₁ % P) / gm₁) + (pid₁ % P) % gm₁ = pid₁ % P :=
      Nat.div_add_mod (pid₁ % P) gm₁
    have h2 : gm₁ * ((pid₂ % P) / gm₁) + (pid₂ % P) % gm₁ = pid₂ % P :=
      Nat.div_add_mod (pid₂ % P) gm₁
    rw [hq, hr] at h1
    omega
  have h1 : P * g₁ + pid₁ % P = pid₁ := Nat.div_add_mod pid₁ P
  have h2 : P * g₂ + pid₂ % P = pid₂ := Nat.div_add_mod pid₂ P
  rw [hgid, hrem] at h1
  omega

/-! ### Memory-independence for load-free `Op`s, masked loads, and masked stores -/

@[local simp] private theorem safeAt_castFloat (b : RegionBounds) (s : BlockState)
    (src dst : FloatDType) {sh : TileShape} (a : Op src.toTileDType sh) :
    Op.SafeAt b s (.castFloat src dst a) = Op.SafeAt b s a := by rw [Op.SafeAt]

@[local simp] private theorem safeAt_withPrecision (b : RegionBounds) (s : BlockState)
    (d : FloatDType) (p : IndexComputePrecision) {sh : TileShape} (a : Op d.toTileDType sh) :
    Op.SafeAt b s (.withPrecision d p a) = Op.SafeAt b s a := by rw [Op.SafeAt]

@[local simp] private theorem safeAt_dotTyped (b : RegionBounds) (s : BlockState)
    (l r o : FloatDType) {batch : TileShape} {M K N : Nat}
    (x : Op l.toTileDType (batch ++ [M, K])) (y : Op r.toTileDType (batch ++ [K, N]))
    (opts : DotOptions) :
    Op.SafeAt b s (.dotTyped l r o x y opts) = (Op.SafeAt b s x ∧ Op.SafeAt b s y) := by
  rw [Op.SafeAt]

@[local simp] private theorem safeAt_dotAcc (b : RegionBounds) (s : BlockState)
    (l r o : FloatDType) {batch : TileShape} {M K N : Nat}
    (x : Op l.toTileDType (batch ++ [M, K])) (y : Op r.toTileDType (batch ++ [K, N]))
    (c : Op o.toTileDType (batch ++ [M, N])) (opts : DotOptions) :
    Op.SafeAt b s (.dotAcc l r o x y c opts) =
      (Op.SafeAt b s x ∧ Op.SafeAt b s y ∧ Op.SafeAt b s c) := by
  rw [Op.SafeAt]

@[local simp] private theorem safeAt_dot (b : RegionBounds) (s : BlockState)
    {batch : TileShape} {M K N : Nat}
    (x : Op .real (batch ++ [M, K])) (y : Op .real (batch ++ [K, N])) (opts : DotOptions) :
    Op.SafeAt b s (.dot x y opts) = (Op.SafeAt b s x ∧ Op.SafeAt b s y) := by
  rw [Op.SafeAt]

@[local simp 1200] private theorem safeAt_expandDim_gen {dt : TileDType} {sh : TileShape}
    (ax : Fin (sh.length + 1)) (a : Op dt sh) (b : RegionBounds) (s : BlockState) :
    Op.SafeAt b s (.expandDim ax a) = Op.SafeAt b s a := by
  rw [Op.SafeAt]

/-- Any `Op` safe under the empty bounds `fun _ => 0` (every load-free expression) evaluates
identically when only `BlockState.mem` changes. -/
private theorem evalOp_withMem_of_safeZero {dt : TileDType} {sh : TileShape}
    (e : Op dt sh) (s : BlockState) (m : RegionName → Nat → MemCell)
    (hs : e.SafeAt (fun _ => 0) s) :
    evalOp e { s with mem := m } = evalOp e s :=
  (evalOp_agreeOn (fun _ => 0) e s { s with mem := m }
    ⟨fun _ _ h => absurd h (Nat.not_lt_zero _), rfl, rfl, rfl, rfl⟩ hs).symm

/-- Pair of `stepStmt` equations for a load-free assignment on `s` and `{ s with mem := m }`. -/
private theorem stepStmt_assign_pair {dt : TileDType} {sh : TileShape}
    (nm : RegName) (e : Op dt sh) (s : BlockState) (m : RegionName → Nat → MemCell)
    (v : Tile dt sh) (he : evalOp e s = some v) (hs : e.SafeAt (fun _ => 0) s) :
    stepStmt (.assign dt sh nm e) s = some (s.setReg nm dt sh v) ∧
    stepStmt (.assign dt sh nm e) { s with mem := m } =
      some { s.setReg nm dt sh v with mem := m } := by
  refine ⟨?_, ?_⟩
  · rw [stepStmt]; simp [he]
  · rw [stepStmt, evalOp_withMem_of_safeZero e s m hs]; simp [he]; rfl

/-- Pair of `stepStmt` equations for an assignment whose RHS already has equal `evalOp` on `s`
and `{ s with mem := m }`. -/
private theorem stepStmt_assign_eq_pair {dt : TileDType} {sh : TileShape}
    (nm : RegName) (e : Op dt sh) (s : BlockState) (m : RegionName → Nat → MemCell)
    (v : Tile dt sh) (he : evalOp e s = some v) (he' : evalOp e { s with mem := m } = some v) :
    stepStmt (.assign dt sh nm e) s = some (s.setReg nm dt sh v) ∧
    stepStmt (.assign dt sh nm e) { s with mem := m } =
      some { s.setReg nm dt sh v with mem := m } := by
  refine ⟨?_, ?_⟩
  · rw [stepStmt]; simp [he]
  · rw [stepStmt]; simp [he']; rfl

/-- Masked pointer load with `other` depends only on initial memory at active lane addresses. -/
private theorem evalOp_load_ptr_maskOther_withMem {dt : TileDType} {sh : TileShape}
    (ptr : Op .ptr sh) (mk : Op .bool sh) (oth : Op dt sh) (pad : PaddingOption)
    (readDom : WriteFootprint) (s : BlockState) (m : RegionName → Nat → MemCell)
    (pv : Tile .ptr sh) (mv : Tile .bool sh) (ov : Tile dt sh)
    (hpSafe : ptr.SafeAt (fun _ => 0) s) (hmSafe : mk.SafeAt (fun _ => 0) s)
    (hoSafe : oth.SafeAt (fun _ => 0) s)
    (hp : evalOp ptr s = some pv) (hm : evalOp mk s = some mv) (ho : evalOp oth s = some ov)
    (hAgree : ∀ r o, readDom (r, o) → m r o = s.mem r o)
    (hIn : ∀ i : TileIndex sh, mv.data i = Bool.true → readDom (pv.data i)) :
    ∃ v, evalOp (.load dt (.ptr ptr) (.maskOther mk oth) pad) s = some v ∧
         evalOp (.load dt (.ptr ptr) (.maskOther mk oth) pad) { s with mem := m } = some v := by
  have hp' := (evalOp_withMem_of_safeZero ptr s m hpSafe).trans hp
  have hm' := (evalOp_withMem_of_safeZero mk s m hmSafe).trans hm
  have ho' := (evalOp_withMem_of_safeZero oth s m hoSafe).trans ho
  refine ⟨⟨fun i => if mv.data i then s.readMemValue dt (pv.data i).1 (pv.data i).2 else ov.data i⟩,
    ?_, ?_⟩
  · simp [evalOp, hp, hm, ho]
  · simp only [evalOp, hp', hm', ho', bind, Option.bind_some, ite_true]
    apply congrArg some; apply Tile.ext; intro i
    by_cases hmi : mv.data i = Bool.true
    · simp only [hmi, ite_true]
      have hcell : m (pv.data i).1 (pv.data i).2 = s.mem (pv.data i).1 (pv.data i).2 :=
        hAgree _ _ (hIn i hmi)
      exact BlockState.readMemValue_congr dt hcell
    · simp [hmi]

/-- Masked region load with `other` depends only on initial memory at active lane addresses. -/
private theorem evalOp_load_region_maskOther_withMem {dt : TileDType} {sh : TileShape}
    (reg : Region dt) (off : Op .nat sh) (mk : Op .bool sh) (oth : Op dt sh) (pad : PaddingOption)
    (readDom : WriteFootprint) (s : BlockState) (m : RegionName → Nat → MemCell)
    (offv : Tile .nat sh) (mv : Tile .bool sh) (ov : Tile dt sh)
    (hoffSafe : off.SafeAt (fun _ => 0) s) (hmSafe : mk.SafeAt (fun _ => 0) s)
    (hoSafe : oth.SafeAt (fun _ => 0) s)
    (hoff : evalOp off s = some offv) (hm : evalOp mk s = some mv) (ho : evalOp oth s = some ov)
    (hAgree : ∀ r o, readDom (r, o) → m r o = s.mem r o)
    (hIn : ∀ i : TileIndex sh, mv.data i = Bool.true → readDom (Region.cast reg, offv.data i)) :
    ∃ v, evalOp (.load dt (.region reg off) (.maskOther mk oth) pad) s = some v ∧
         evalOp (.load dt (.region reg off) (.maskOther mk oth) pad) { s with mem := m } = some v := by
  have hoff' := (evalOp_withMem_of_safeZero off s m hoffSafe).trans hoff
  have hm' := (evalOp_withMem_of_safeZero mk s m hmSafe).trans hm
  have ho' := (evalOp_withMem_of_safeZero oth s m hoSafe).trans ho
  refine ⟨⟨fun i => if mv.data i then s.readMemValue dt (Region.cast reg) (offv.data i) else ov.data i⟩,
    ?_, ?_⟩
  · simp [evalOp, hoff, hm, ho]
  · simp only [evalOp, hoff', hm', ho', bind, Option.bind_some, ite_true]
    apply congrArg some; apply Tile.ext; intro i
    by_cases hmi : mv.data i = Bool.true
    · simp only [hmi, ite_true]
      have hcell : m (Region.cast reg) (offv.data i) = s.mem (Region.cast reg) (offv.data i) :=
        hAgree _ _ (hIn i hmi)
      exact BlockState.readMemValue_congr dt hcell
    · simp [hmi]

/-- Unmasked `blockPtr` load depends only on initial memory at in-bounds block-pointer addresses. -/
private theorem evalOp_load_blockPtr_none_withMem {dt : TileDType} {sh : TileShape}
    (ptr : Op .blockPtr sh) (bc : List Nat) (pad : PaddingOption)
    (readDom : WriteFootprint) (s : BlockState) (m : RegionName → Nat → MemCell)
    (pv : Tile .blockPtr sh)
    (hpSafe : ptr.SafeAt (fun _ => 0) s) (hp : evalOp ptr s = some pv)
    (hAgree : ∀ r o, readDom (r, o) → m r o = s.mem r o)
    (hIn : ∀ i : TileIndex sh,
      (pv.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true →
      readDom ((pv.data i).region, (pv.data i).address (TileShape.indexToList sh i))) :
    ∃ v, evalOp (.load dt (.blockPtr ptr bc) .none pad) s = some v ∧
         evalOp (.load dt (.blockPtr ptr bc) .none pad) { s with mem := m } = some v := by
  have hp' := (evalOp_withMem_of_safeZero ptr s m hpSafe).trans hp
  refine ⟨⟨fun i =>
    let bp := pv.data i
    let idx := TileShape.indexToList sh i
    if bp.inBounds idx bc then s.readMemValue dt bp.region (bp.address idx)
    else s.paddingValue dt pad bp.region (bp.address idx)⟩, ?_, ?_⟩
  · simp [evalOp, hp]
  · simp only [evalOp, hp', bind, Option.bind_some]
    apply congrArg some; apply Tile.ext; intro i
    dsimp only
    by_cases hib : (pv.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true
    · simp only [hib, ite_true]
      have hcell : m (pv.data i).region ((pv.data i).address (TileShape.indexToList sh i)) =
          s.mem (pv.data i).region ((pv.data i).address (TileShape.indexToList sh i)) :=
        hAgree _ _ (hIn i hib)
      exact BlockState.readMemValue_congr dt hcell
    · simp only [hib, Bool.false_eq_true, ite_false]
      cases dt <;> cases pad <;> rfl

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

/-- Masked pointer store: writes stay inside `own`, and every cell in `own` that is actively
covered receives identical content from `s` and `{ s with mem := m }`. -/
private theorem stepStmt_store_ptr_mask_structural {dt : TileDType} {sh : TileShape}
    (ptr : Op .ptr sh) (val : Op dt sh) (mk : Op .bool sh)
    (own : WriteFootprint) (s : BlockState) (m : RegionName → Nat → MemCell)
    (pv : Tile .ptr sh) (vv : Tile dt sh) (mv : Tile .bool sh)
    (hpSafe : ptr.SafeAt (fun _ => 0) s) (hvSafe : val.SafeAt (fun _ => 0) s)
    (hmSafe : mk.SafeAt (fun _ => 0) s)
    (hp : evalOp ptr s = some pv) (hv : evalOp val s = some vv) (hm : evalOp mk s = some mv)
    (hSub : ∀ i : TileIndex sh, mv.data i = Bool.true → own (pv.data i))
    (hCov : ∀ r o, own (r, o) → ∃ i : TileIndex sh, mv.data i = Bool.true ∧ pv.data i = (r, o)) :
    ∃ F F',
      stepStmt (.store dt sh (.ptr ptr) val (.mask mk)) s = some F ∧
      stepStmt (.store dt sh (.ptr ptr) val (.mask mk)) { s with mem := m } = some F' ∧
      BlockState.WriteWithin own s F ∧
      BlockState.WriteWithin own { s with mem := m } F' ∧
      F.regs = s.regs ∧ F.pids = s.pids ∧ F.numPids = s.numPids ∧ F.undef = s.undef ∧
      F'.regs = s.regs ∧ F'.pids = s.pids ∧ F'.numPids = s.numPids ∧ F'.undef = s.undef ∧
      (∀ r o, own (r, o) → F'.mem r o = F.mem r o) := by
  have hp' := (evalOp_withMem_of_safeZero ptr s m hpSafe).trans hp
  have hv' := (evalOp_withMem_of_safeZero val s m hvSafe).trans hv
  have hm' := (evalOp_withMem_of_safeZero mk s m hmSafe).trans hm
  let body (acc : BlockState) (i : TileIndex sh) : BlockState :=
    if mv.data i then acc.writeMemTyped dt (pv.data i).1 (pv.data i).2 (vv.data i) else acc
  let F := (TileShape.allIndices sh).foldl body s
  let F' := (TileShape.allIndices sh).foldl body { s with mem := m }
  have hAux : ∀ (l : List (TileIndex sh)) (st : BlockState),
      (l.foldl body st).regs = st.regs ∧ (l.foldl body st).pids = st.pids ∧
      (l.foldl body st).numPids = st.numPids ∧ (l.foldl body st).undef = st.undef := by
    intro l
    induction l with
    | nil => intro st; exact ⟨rfl, rfl, rfl, rfl⟩
    | cons a rest ih =>
      intro st
      rw [List.foldl_cons]
      have h1 := ih (body st a)
      have h2 : (body st a).regs = st.regs ∧ (body st a).pids = st.pids ∧
          (body st a).numPids = st.numPids ∧ (body st a).undef = st.undef := by
        dsimp only [body]
        split
        · cases dt <;> simp [BlockState.writeMemTyped, BlockState.writeMemAs]
        · exact ⟨rfl, rfl, rfl, rfl⟩
      exact ⟨h1.1.trans h2.1, h1.2.1.trans h2.2.1, h1.2.2.1.trans h2.2.2.1, h1.2.2.2.trans h2.2.2.2⟩
  have hStep : stepStmt (.store dt sh (.ptr ptr) val (.mask mk)) s = some F := by
    rw [stepStmt]; simp [hv, hm, hp, F, body]
  have hStep' : stepStmt (.store dt sh (.ptr ptr) val (.mask mk)) { s with mem := m } = some F' := by
    rw [stepStmt]; simp [hv', hm', hp', F', body]
  have hW : BlockState.WriteWithin own s F :=
    BlockState.foldl_writeMemTypedAt_masked_writeWithin dt
      (fun i => (pv.data i).1) (fun i => (pv.data i).2) vv.data mv.data
      (TileShape.allIndices sh) s (fun i _ hact => hSub i hact)
  have hW' : BlockState.WriteWithin own { s with mem := m } F' :=
    BlockState.foldl_writeMemTypedAt_masked_writeWithin dt
      (fun i => (pv.data i).1) (fun i => (pv.data i).2) vv.data mv.data
      (TileShape.allIndices sh) { s with mem := m } (fun i _ hact => hSub i hact)
  have hEq : ∀ r o, own (r, o) → F'.mem r o = F.mem r o := by
    intro r o hown
    obtain ⟨i, hact, hpi⟩ := hCov r o hown
    exact foldl_writeMemTyped_hit_congr dt
      (fun i => (pv.data i).1) (fun i => (pv.data i).2) vv.data mv.data
      (TileShape.allIndices sh) { s with mem := m } s r o
      ⟨i, TileShape.mem_allIndices sh i, hact, congrArg Prod.fst hpi, congrArg Prod.snd hpi⟩
  have hA1 := hAux (TileShape.allIndices sh) s
  have hA2 := hAux (TileShape.allIndices sh) { s with mem := m }
  exact ⟨F, F', hStep, hStep', hW, hW', hA1.1, hA1.2.1, hA1.2.2.1, hA1.2.2.2,
    hA2.1, hA2.2.1, hA2.2.2.1, hA2.2.2.2, hEq⟩

/-- Masked region store structural lemma. -/
private theorem stepStmt_store_region_mask_structural {dt : TileDType} {sh : TileShape}
    (reg : Region dt) (off : Op .nat sh) (val : Op dt sh) (mk : Op .bool sh)
    (own : WriteFootprint) (s : BlockState) (m : RegionName → Nat → MemCell)
    (offv : Tile .nat sh) (vv : Tile dt sh) (mv : Tile .bool sh)
    (hoffSafe : off.SafeAt (fun _ => 0) s) (hvSafe : val.SafeAt (fun _ => 0) s)
    (hmSafe : mk.SafeAt (fun _ => 0) s)
    (hoff : evalOp off s = some offv) (hv : evalOp val s = some vv) (hm : evalOp mk s = some mv)
    (hSub : ∀ i : TileIndex sh, mv.data i = Bool.true → own (Region.cast reg, offv.data i))
    (hCov : ∀ r o, own (r, o) →
      ∃ i : TileIndex sh, mv.data i = Bool.true ∧ Region.cast reg = r ∧ offv.data i = o) :
    ∃ F F',
      stepStmt (.store dt sh (.region reg off) val (.mask mk)) s = some F ∧
      stepStmt (.store dt sh (.region reg off) val (.mask mk)) { s with mem := m } = some F' ∧
      BlockState.WriteWithin own s F ∧
      (∀ r o, own (r, o) → F'.mem r o = F.mem r o) := by
  have hoff' := (evalOp_withMem_of_safeZero off s m hoffSafe).trans hoff
  have hv' := (evalOp_withMem_of_safeZero val s m hvSafe).trans hv
  have hm' := (evalOp_withMem_of_safeZero mk s m hmSafe).trans hm
  let body (acc : BlockState) (i : TileIndex sh) : BlockState :=
    if mv.data i then acc.writeMemTyped dt (Region.cast reg) (offv.data i) (vv.data i) else acc
  let F := (TileShape.allIndices sh).foldl body s
  let F' := (TileShape.allIndices sh).foldl body { s with mem := m }
  refine ⟨F, F', ?_, ?_, ?_, ?_⟩
  · rw [stepStmt]; simp [hv, hm, hoff, F, body]
  · rw [stepStmt]; simp [hv', hm', hoff', F', body]
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin dt
      (fun _ => Region.cast reg) offv.data vv.data mv.data
      (TileShape.allIndices sh) s (fun i _ hact => hSub i hact)
  · intro r o hown
    obtain ⟨i, hact, hr, ho⟩ := hCov r o hown
    exact foldl_writeMemTyped_hit_congr dt
      (fun _ => Region.cast reg) offv.data vv.data mv.data
      (TileShape.allIndices sh) { s with mem := m } s r o
      ⟨i, TileShape.mem_allIndices sh i, hact, hr, ho⟩

/-- Unmasked `blockPtr` store structural lemma. -/
private theorem stepStmt_store_blockPtr_none_structural {dt : TileDType} {sh : TileShape}
    (ptr : Op .blockPtr sh) (bc : List Nat) (val : Op dt sh)
    (own : WriteFootprint) (s : BlockState) (m : RegionName → Nat → MemCell)
    (pv : Tile .blockPtr sh) (vv : Tile dt sh)
    (hpSafe : ptr.SafeAt (fun _ => 0) s) (hvSafe : val.SafeAt (fun _ => 0) s)
    (hp : evalOp ptr s = some pv) (hv : evalOp val s = some vv)
    (hSub : ∀ i : TileIndex sh,
      (pv.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true →
      own ((pv.data i).region, (pv.data i).address (TileShape.indexToList sh i)))
    (hCov : ∀ r o, own (r, o) →
      ∃ i : TileIndex sh,
        (pv.data i).inBounds (TileShape.indexToList sh i) bc = Bool.true ∧
        (pv.data i).region = r ∧
        (pv.data i).address (TileShape.indexToList sh i) = o) :
    ∃ F F',
      stepStmt (.store dt sh (.blockPtr ptr bc) val .none) s = some F ∧
      stepStmt (.store dt sh (.blockPtr ptr bc) val .none) { s with mem := m } = some F' ∧
      BlockState.WriteWithin own s F ∧
      (∀ r o, own (r, o) → F'.mem r o = F.mem r o) := by
  have hp' := (evalOp_withMem_of_safeZero ptr s m hpSafe).trans hp
  have hv' := (evalOp_withMem_of_safeZero val s m hvSafe).trans hv
  let act (i : TileIndex sh) : Bool := (pv.data i).inBounds (TileShape.indexToList sh i) bc
  let body (acc : BlockState) (i : TileIndex sh) : BlockState :=
    if act i then acc.writeMemTyped dt (pv.data i).region
      ((pv.data i).address (TileShape.indexToList sh i)) (vv.data i) else acc
  let F := (TileShape.allIndices sh).foldl body s
  let F' := (TileShape.allIndices sh).foldl body { s with mem := m }
  refine ⟨F, F', ?_, ?_, ?_, ?_⟩
  · rw [stepStmt]; simp [hv, hp, F, body, act]
  · rw [stepStmt]; simp [hv', hp', F', body, act]
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin dt
      (fun i => (pv.data i).region) (fun i => (pv.data i).address (TileShape.indexToList sh i))
      vv.data act (TileShape.allIndices sh) s (fun i _ hact => hSub i hact)
  · intro r o hown
    obtain ⟨i, hact, hr, ho⟩ := hCov r o hown
    exact foldl_writeMemTyped_hit_congr dt
      (fun i => (pv.data i).region) (fun i => (pv.data i).address (TileShape.indexToList sh i))
      vv.data act (TileShape.allIndices sh) { s with mem := m } s r o
      ⟨i, TileShape.mem_allIndices sh i, hact, hr, ho⟩

/-! ### Loop-invariant preservation lemmas (read-only K-loops & persistent outer loops) -/

/-- Read-only `forRange` loop (step 1): preserves `mem` and transports identically to
`{ s with mem := m }` whenever each iteration is memory-preserving and agrees on `readDom`. -/
private theorem stepForRangeAux_readonly (idx : RegName) (body : List Stmt)
    (readDom : WriteFootprint) (Inv : Nat → BlockState → Prop) (stop : Nat)
    (hStep : ∀ (k : Nat) (st : BlockState), k < stop → Inv k st →
      ∃ st', stepStmts body (st.setReg idx .nat [] (Tile.scalar k)) = some st' ∧
        st'.mem = st.mem ∧ Inv (k + 1) st' ∧
        (∀ m, (∀ r o, readDom (r, o) → m r o = st.mem r o) →
          stepStmts body ({ st with mem := m }.setReg idx .nat [] (Tile.scalar k)) =
            some { st' with mem := m })) :
    ∀ (cur : Nat) (st : BlockState), cur ≤ stop → Inv cur st →
      ∃ F, stepForRangeAux idx cur stop 1 body st = some F ∧
        F.mem = st.mem ∧ Inv stop F ∧
        (∀ m, (∀ r o, readDom (r, o) → m r o = st.mem r o) →
          stepForRangeAux idx cur stop 1 body { st with mem := m } = some { F with mem := m }) := by
  intro cur
  induction hrem : stop - cur generalizing cur with
  | zero =>
    intro st hle hInv
    have heq : cur = stop := by omega
    subst heq
    refine ⟨st, ?_, rfl, hInv, ?_⟩
    · rw [stepForRangeAux]; simp
    · intro m _; rw [stepForRangeAux]; simp
  | succ d ih =>
    intro st hle hInv
    have hlt : cur < stop := by omega
    obtain ⟨st', hBody, hMem', hInv', hBodyM⟩ := hStep cur st hlt hInv
    obtain ⟨F, hLoop, hMemF, hInvF, hLoopM⟩ := ih (cur + 1) (by omega) st' (by omega) hInv'
    refine ⟨F, ?_, hMemF.trans hMem', hInvF, ?_⟩
    · rw [stepForRangeAux]; simp [hlt, hBody, hLoop]
    · intro m hAg
      have hAg' : ∀ r o, readDom (r, o) → m r o = st'.mem r o := by
        intro r o hr; rw [hMem']; exact hAg r o hr
      rw [stepForRangeAux]; simp [hlt, hBodyM m hAg, hLoopM m hAg']

/-- Read-only `forRangeInt` loop (step 1, starting at `0` up to `(stop : Int)`). -/
private theorem stepForRangeIntAux_readonly (idx : RegName) (body : List Stmt)
    (readDom : WriteFootprint) (Inv : Nat → BlockState → Prop) (stop : Nat)
    (hStep : ∀ (k : Nat) (st : BlockState), k < stop → Inv k st →
      ∃ st', stepStmts body (st.setReg idx .int [] (Tile.scalar (Int.ofNat k))) = some st' ∧
        st'.mem = st.mem ∧ Inv (k + 1) st' ∧
        (∀ m, (∀ r o, readDom (r, o) → m r o = st.mem r o) →
          stepStmts body ({ st with mem := m }.setReg idx .int [] (Tile.scalar (Int.ofNat k))) =
            some { st' with mem := m })) :
    ∀ (cur : Nat) (st : BlockState), cur ≤ stop → Inv cur st →
      ∃ F, stepForRangeIntAux idx (Int.ofNat cur) (Int.ofNat stop) 1 body st = some F ∧
        F.mem = st.mem ∧ Inv stop F ∧
        (∀ m, (∀ r o, readDom (r, o) → m r o = st.mem r o) →
          stepForRangeIntAux idx (Int.ofNat cur) (Int.ofNat stop) 1 body { st with mem := m } =
            some { F with mem := m }) := by
  intro cur
  induction hrem : stop - cur generalizing cur with
  | zero =>
    intro st hle hInv
    have heq : cur = stop := by omega
    subst heq
    refine ⟨st, ?_, rfl, hInv, ?_⟩
    · rw [stepForRangeIntAux]; simp
    · intro m _; rw [stepForRangeIntAux]; simp
  | succ d ih =>
    intro st hle hInv
    have hlt : cur < stop := by omega
    have hltI : Int.ofNat cur < Int.ofNat stop := Int.ofNat_lt.mpr hlt
    obtain ⟨st', hBody, hMem', hInv', hBodyM⟩ := hStep cur st hlt hInv
    have hNext : Int.ofNat cur + ((1 : Nat) : Int) = Int.ofNat (cur + 1) := by
      simp only [Int.ofNat_eq_natCast]; omega
    obtain ⟨F, hLoop, hMemF, hInvF, hLoopM⟩ := ih (cur + 1) (by omega) st' (by omega) hInv'
    refine ⟨F, ?_, hMemF.trans hMem', hInvF, ?_⟩
    · rw [stepForRangeIntAux, if_neg (by decide), if_pos hltI, hBody]; dsimp only; rw [hNext, hLoop]
    · intro m hAg
      have hAg' : ∀ r o, readDom (r, o) → m r o = st'.mem r o := by
        intro r o hr; rw [hMem']; exact hAg r o hr
      rw [stepForRangeIntAux, if_neg (by decide), if_pos hltI, hBodyM m hAg]; dsimp only
      rw [hNext, hLoopM m hAg']

/-- Persistent outer `forRangeInt` loop (step 1, starting at `0` up to `(stop : Int)`):
each iteration writes strictly inside `ownTile k ⊆ own`, never touches `readDom`, and produces
identical memory on `ownTile k` from any initial memory agreeing on `readDom`. -/
private theorem stepForRangeIntAux_persistent (idx : RegName) (body : List Stmt)
    (own readDom : WriteFootprint) (ownTile : Nat → WriteFootprint)
    (Inv : Nat → BlockState → Prop) (stop : Nat)
    (hSubOwn : ∀ k, k < stop → ∀ a, ownTile k a → own a)
    (hDisjRead : ∀ k, k < stop → WriteFootprint.disjoint (ownTile k) readDom)
    (hStep : ∀ (k : Nat) (st : BlockState) (m : RegionName → Nat → MemCell),
      k < stop → Inv k st →
      (∀ r o, readDom (r, o) → m r o = st.mem r o) →
      ∃ st' stM',
        stepStmts body (st.setReg idx .int [] (Tile.scalar (Int.ofNat k))) = some st' ∧
        stepStmts body ({ st with mem := m }.setReg idx .int [] (Tile.scalar (Int.ofNat k))) = some stM' ∧
        BlockState.WriteWithin (ownTile k) st st' ∧
        BlockState.WriteWithin (ownTile k) { st with mem := m } stM' ∧
        stM'.regs = st'.regs ∧ stM'.pids = st'.pids ∧
        stM'.numPids = st'.numPids ∧ stM'.undef = st'.undef ∧
        Inv (k + 1) st' ∧
        (∀ r o, ownTile k (r, o) → stM'.mem r o = st'.mem r o)) :
    ∀ (cur : Nat) (st : BlockState) (m : RegionName → Nat → MemCell),
      cur ≤ stop → Inv cur st →
      (∀ r o, readDom (r, o) → m r o = st.mem r o) →
      (∀ j, j < cur → ∀ r o, ownTile j (r, o) → m r o = st.mem r o) →
      ∃ F F',
        stepForRangeIntAux idx (Int.ofNat cur) (Int.ofNat stop) 1 body st = some F ∧
        stepForRangeIntAux idx (Int.ofNat cur) (Int.ofNat stop) 1 body { st with mem := m } = some F' ∧
        BlockState.WriteWithin own st F ∧
        (∀ j, j < stop → ∀ r o, ownTile j (r, o) → F'.mem r o = F.mem r o) := by
  intro cur
  induction hrem : stop - cur generalizing cur with
  | zero =>
    intro st m hle _ _ hPrev
    have heq : cur = stop := by omega
    subst heq
    refine ⟨st, { st with mem := m }, ?_, ?_, fun _ _ _ => rfl, hPrev⟩
    · rw [stepForRangeIntAux]; simp
    · rw [stepForRangeIntAux]; simp
  | succ d ih =>
    intro st m hle hInv hRead hPrev
    have hlt : cur < stop := by omega
    have hltI : Int.ofNat cur < Int.ofNat stop := Int.ofNat_lt.mpr hlt
    obtain ⟨st', stM', hBody, hBodyM, hW, hWM, hRegs, hPids, hNumPids, hUndef, hInv', hTileEq⟩ :=
      hStep cur st m hlt hInv hRead
    have hNext : Int.ofNat cur + ((1 : Nat) : Int) = Int.ofNat (cur + 1) := by
      simp only [Int.ofNat_eq_natCast]; omega
    have hStMEq : stM' = { st' with mem := stM'.mem } := by
      cases st'; cases stM'; simp only at hRegs hPids hNumPids hUndef
      subst hRegs; subst hPids; subst hNumPids; subst hUndef; rfl
    have hRead' : ∀ r o, readDom (r, o) → stM'.mem r o = st'.mem r o := by
      intro r o hr
      have hnot : ¬ ownTile cur (r, o) := fun ho => hDisjRead cur hlt (r, o) ho hr
      have h1 : st.mem r o = st'.mem r o := hW r o hnot
      have h2 : m r o = stM'.mem r o := hWM r o hnot
      rw [← h2, ← h1]; exact hRead r o hr
    have hPrev' : ∀ j, j < cur + 1 → ∀ r o, ownTile j (r, o) → stM'.mem r o = st'.mem r o := by
      intro j hj r o hoj
      by_cases hcur : ownTile cur (r, o)
      · exact hTileEq r o hcur
      · have hjlt : j < cur := by
          rcases Nat.lt_succ_iff_lt_or_eq.mp hj with h | rfl
          · exact h
          · exact absurd hoj hcur
        have h1 : st.mem r o = st'.mem r o := hW r o hcur
        have h2 : m r o = stM'.mem r o := hWM r o hcur
        rw [← h2, ← h1]; exact hPrev j hjlt r o hoj
    obtain ⟨F, F', hLoop, hLoopM, hWF, hEqF⟩ :=
      ih (cur + 1) (by omega) st' stM'.mem (by omega) hInv' hRead' hPrev'
    refine ⟨F, F', ?_, ?_, ?_, hEqF⟩
    · rw [stepForRangeIntAux, if_neg (by decide), if_pos hltI, hBody]; dsimp only; rw [hNext, hLoop]
    · rw [stepForRangeIntAux, if_neg (by decide), if_pos hltI, hBodyM]; dsimp only
      rw [hNext, hStMEq, hLoopM]
    · intro r o hnot
      have hnotCur : ¬ ownTile cur (r, o) := fun hc => hnot (hSubOwn cur hlt _ hc)
      exact (hW r o hnotCur).trans (hWF r o hnot)

/-! ### Local `evalOp` reduction lemmas -/

@[local simp 1600] private theorem evalOp_expandDim_1 {dt : TileDType} (n : Nat)
    (a : Op dt [n]) (s : BlockState) :
    evalOp (shape := [n, 1]) (.expandDim (shape := [n]) 1 a) s =
      (evalOp a s).bind (fun va => some ⟨fun ⟨i, ⟨_, _⟩⟩ => va.data ⟨i, PUnit.unit⟩⟩) := by
  change evalOp (shape := TileShape.insertAxis [n] 1 1) _ s = _
  rw [evalOp_expandDim]; cases evalOp a s <;> rfl

@[local simp 1600] private theorem evalOp_expandDim_0 {dt : TileDType} (n : Nat)
    (a : Op dt [n]) (s : BlockState) :
    evalOp (shape := [1, n]) (.expandDim (shape := [n]) 0 a) s =
      (evalOp a s).bind (fun va => some ⟨fun ⟨_, ⟨j, _⟩⟩ => va.data ⟨j, PUnit.unit⟩⟩) := by
  change evalOp (shape := TileShape.insertAxis [n] 0 1) _ s = _
  rw [evalOp_expandDim]; cases evalOp a s <;> rfl

@[local simp 1200] private theorem evalOp_castNatToInt_expand1 (n : Nat)
    (a : Op .nat [n]) (s : BlockState) :
    evalOp (shape := [n, 1])
      (@Op.castNatToInt (TileShape.insertAxis [n] 1 1) (.expandDim (shape := [n]) 1 a)) s =
      (evalOp a s).bind (fun va => some ⟨fun ⟨i, ⟨_, _⟩⟩ => Int.ofNat (va.data ⟨i, PUnit.unit⟩)⟩) := by
  change evalOp (shape := TileShape.insertAxis [n] 1 1) _ s = _
  conv_lhs => unfold evalOp
  simp only [evalOp_expandDim, bind]
  cases evalOp a s with
  | none => rfl
  | some va =>
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨j, u⟩⟩; cases u
    rfl

@[local simp 1200] private theorem evalOp_castNatToInt_expand0 (n : Nat)
    (a : Op .nat [n]) (s : BlockState) :
    evalOp (shape := [1, n])
      (@Op.castNatToInt (TileShape.insertAxis [n] 0 1) (.expandDim (shape := [n]) 0 a)) s =
      (evalOp a s).bind (fun va => some ⟨fun ⟨_, ⟨j, _⟩⟩ => Int.ofNat (va.data ⟨j, PUnit.unit⟩)⟩) := by
  change evalOp (shape := TileShape.insertAxis [n] 0 1) _ s = _
  conv_lhs => unfold evalOp
  simp only [evalOp_expandDim, bind]
  cases evalOp a s with
  | none => rfl
  | some va =>
    apply congrArg some; apply Tile.ext; intro ⟨i, ⟨j, u⟩⟩; cases u
    rfl

@[local simp 1200] private theorem safeAt_castNatToInt_expand1 (n : Nat)
    (a : Op .nat [n]) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt (shape := [n, 1]) bounds s
      (@Op.castNatToInt (TileShape.insertAxis [n] 1 1) (.expandDim (shape := [n]) 1 a)) ↔
      Op.SafeAt bounds s a := by
  change Op.SafeAt (shape := TileShape.insertAxis [n] 1 1) bounds s _ ↔ _
  simp [Op.SafeAt]

@[local simp 1200] private theorem safeAt_castNatToInt_expand0 (n : Nat)
    (a : Op .nat [n]) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt (shape := [1, n]) bounds s
      (@Op.castNatToInt (TileShape.insertAxis [n] 0 1) (.expandDim (shape := [n]) 0 a)) ↔
      Op.SafeAt bounds s a := by
  change Op.SafeAt (shape := TileShape.insertAxis [n] 0 1) bounds s _ ↔ _
  simp [Op.SafeAt]

@[local simp 1200] private theorem safeAt_expandDim_1 {dt : TileDType} (n : Nat)
    (a : Op dt [n]) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt (shape := [n, 1]) bounds s (.expandDim (shape := [n]) 1 a) ↔
      Op.SafeAt bounds s a := by
  change Op.SafeAt (shape := TileShape.insertAxis [n] 1 1) bounds s _ ↔ _
  simp

@[local simp 1200] private theorem safeAt_expandDim_0 {dt : TileDType} (n : Nat)
    (a : Op dt [n]) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt (shape := [1, n]) bounds s (.expandDim (shape := [n]) 0 a) ↔
      Op.SafeAt bounds s a := by
  change Op.SafeAt (shape := TileShape.insertAxis [n] 0 1) bounds s _ ↔ _
  simp

@[local simp] private theorem evalOp_constInt_l (n : Int) (s : BlockState) :
    evalOp (.constInt n) s = some (Tile.scalar n) := by simp [evalOp]

@[local simp] private theorem evalOp_constBool_l (b : Bool) (s : BlockState) :
    evalOp (.constBool b) s = some (Tile.scalar b) := by simp [evalOp]

@[local simp] private theorem evalOp_constFloat_l (d : FloatDType) (c : ℝ) (s : BlockState) :
    evalOp (.constFloat d c) s = some (Tile.scalar (d.ofReal c)) := by simp [evalOp]

@[local simp] private theorem evalOp_castNatToInt_l {sh : TileShape} (a : Op .nat sh) (s : BlockState) :
    evalOp (.castNatToInt a) s = (evalOp a s).bind (fun va => some ⟨fun i => Int.ofNat (va.data i)⟩) := by
  simp [evalOp]

@[local simp] private theorem evalOp_castIntToNat_l {sh : TileShape} (a : Op .int sh) (s : BlockState) :
    evalOp (.castIntToNat a) s = (evalOp a s).bind (fun va => some ⟨fun i => (va.data i).toNat⟩) := by
  simp [evalOp]

@[local simp] private theorem evalOp_withPrecision_l {d : FloatDType} {sh : TileShape}
    (p : IndexComputePrecision) (a : Op d.toTileDType sh) (s : BlockState) :
    evalOp (.withPrecision d p a) s = evalOp a s := by simp [evalOp]

@[local simp] private theorem evalOp_broadcast_l {d : TileDType} (e : Op d []) (sh : TileShape)
    (s : BlockState) :
    evalOp (.broadcast e sh) s = (evalOp e s).bind (fun v => some ⟨fun _ => v.data PUnit.unit⟩) := by
  simp [evalOp]

@[local simp] private theorem evalOp_floorDiv_l {dt : TileDType} (h : IntegralDType dt)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dt a) (y : Op dt b) (s : BlockState) :
    evalOp (.floorDiv h bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.bop h.floorDiv bc vx vy))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_mod_l {dt : TileDType} (h : IntegralDType dt)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dt a) (y : Op dt b) (s : BlockState) :
    evalOp (.mod h bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.bop h.mod bc vx vy))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_lt_l {dt : TileDType} (h : ComparableDType dt)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dt a) (y : Op dt b) (s : BlockState) :
    evalOp (.lt h bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.cop h.lt bc vx vy))) := by
  simp

@[local simp] private theorem evalOp_le_l {dt : TileDType} (h : ComparableDType dt)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dt a) (y : Op dt b) (s : BlockState) :
    evalOp (.le h bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.cop h.le bc vx vy))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_ge_l {dt : TileDType} (h : ComparableDType dt)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dt a) (y : Op dt b) (s : BlockState) :
    evalOp (.ge h bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.cop h.ge bc vx vy))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_ne_l {dt : TileDType} (h : ComparableDType dt)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dt a) (y : Op dt b) (s : BlockState) :
    evalOp (.ne h bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.cop h.ne bc vx vy))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_eq_l {dt : TileDType} (h : ComparableDType dt)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dt a) (y : Op dt b) (s : BlockState) :
    evalOp (.eq h bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.cop h.eq bc vx vy))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_add_l {dt : TileDType} (h : NumericDType dt)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dt a) (y : Op dt b) (s : BlockState) :
    evalOp (.add h bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.bop h.add bc vx vy))) := by
  simp

@[local simp] private theorem evalOp_mul_l {dt : TileDType} (h : NumericDType dt)
    {a b out : TileShape} (bc : Broadcast a b out) (x : Op dt a) (y : Op dt b) (s : BlockState) :
    evalOp (.mul h bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.bop h.mul bc vx vy))) := by
  simp

private abbrev evalOp_broadcast {d : TileDType} (e : Op d []) (sh : TileShape) (s : BlockState) :=
  evalOp_broadcast_l e sh s

@[local simp] private theorem evalOp_boolAnd_l {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .bool a) (y : Op .bool b) (s : BlockState) :
    evalOp (.boolAnd bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.bop (· && ·) bc vx vy))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_where_l {dt : TileDType} {sh : TileShape}
    (c : Op .bool sh) (x y : Op dt sh) (s : BlockState) :
    evalOp (.where c x y) s =
      (evalOp c s).bind (fun vc => (evalOp x s).bind (fun vx =>
        (evalOp y s).bind (fun vy => some (Tile.select vc vx vy)))) := by
  simp

@[local simp] private theorem evalOp_ptrBase_l {dt : TileDType} (r : Region dt) (s : BlockState) :
    evalOp (.ptrBase r) s = some (Tile.scalar (Region.cast r, 0)) := by simp [evalOp]

@[local simp] private theorem evalOp_ptrAdd_l {a b out : TileShape} (bc : Broadcast a b out)
    (p : Op .ptr a) (o : Op .nat b) (s : BlockState) :
    evalOp (.ptrAdd bc p o) s =
      (evalOp p s).bind (fun vp => (evalOp o s).bind (fun vo => some (Tile.ptrAdd bc vp vo))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_natRequire_l {sh : TileShape}
    (c : Op .bool sh) (a : Op .nat sh) (s : BlockState) :
    evalOp (.natRequire c a) s =
      (evalOp c s).bind (fun vc => (evalOp a s).bind (fun va =>
        if (TileShape.allIndices sh).all (fun i => vc.data i) then some va else none)) := by
  simp

@[local simp] private theorem evalOp_intRequire_l {sh : TileShape}
    (c : Op .bool sh) (a : Op .int sh) (s : BlockState) :
    evalOp (.intRequire c a) s =
      (evalOp c s).bind (fun vc => (evalOp a s).bind (fun va =>
        if (TileShape.allIndices sh).all (fun i => vc.data i) then some va else none)) := by
  simp

@[local simp] private theorem evalOp_dot_l {batch : TileShape} {M K N : Nat}
    (a : Op .real (batch ++ [M, K])) (b : Op .real (batch ++ [K, N]))
    (opts : DotOptions) (s : BlockState) :
    evalOp (.dot a b opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb => some (Tile.dot batch va vb))) := by
  simp

@[local simp] private theorem evalOp_dot_2d {M K N : Nat}
    (a : Op .real [M, K]) (b : Op .real [K, N])
    (opts : DotOptions) (s : BlockState) :
    evalOp (.dot (batch := []) a b opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb => some (Tile.dot [] va vb))) :=
  evalOp_dot_l (batch := []) a b opts s

@[local simp] private theorem evalOp_castFloat_real_real {sh : TileShape}
    (a : Op .real sh) (s : BlockState) :
    evalOp (Op.castFloat .real .real a) s =
      (evalOp a s).bind (fun va => some ⟨fun i => FloatDType.cast .real .real (va.data i)⟩) :=
  evalOp_castFloat .real .real a s

@[local simp 1200] private theorem safeAt_castFloat_real_real {sh : TileShape}
    (a : Op .real sh) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.castFloat .real .real a) ↔ Op.SafeAt bounds s a :=
  iff_of_eq (safeAt_castFloat bounds s .real .real a)

@[local simp 1200] private theorem evalOp_withPrecision_real {sh : TileShape}
    (p : IndexComputePrecision) (a : Op .real sh) (s : BlockState) :
    evalOp (.withPrecision .real p a) s = evalOp a s :=
  evalOp_withPrecision_l (d := .real) p a s

@[local simp 1200] private theorem safeAt_withPrecision_real {sh : TileShape}
    (p : IndexComputePrecision) (a : Op .real sh) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (.withPrecision .real p a) ↔ Op.SafeAt bounds s a :=
  iff_of_eq (safeAt_withPrecision bounds s .real p a)

@[local simp 1200] private theorem safeAt_dot_2d {M K N : Nat}
    (a : Op .real [M, K]) (b : Op .real [K, N]) (opts : DotOptions)
    (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (.dot (batch := []) a b opts) ↔
      Op.SafeAt bounds s a ∧ Op.SafeAt bounds s b :=
  iff_of_eq (safeAt_dot bounds s (batch := []) a b opts)

@[local simp 1200] private theorem safeAt_dotAcc_2d (l r o : FloatDType) {M K N : Nat}
    (a : Op l.toTileDType [M, K]) (b : Op r.toTileDType [K, N])
    (c : Op o.toTileDType [M, N]) (opts : DotOptions)
    (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (.dotAcc (batch := []) l r o a b c opts) ↔
      Op.SafeAt bounds s a ∧ Op.SafeAt bounds s b ∧ Op.SafeAt bounds s c :=
  iff_of_eq (safeAt_dotAcc bounds s l r o (batch := []) a b c opts)

@[local simp] private theorem evalOp_dotTyped_l (l r o : FloatDType) {batch : TileShape} {M K N : Nat}
    (a : Op l.toTileDType (batch ++ [M, K])) (b : Op r.toTileDType (batch ++ [K, N]))
    (opts : DotOptions) (s : BlockState) :
    evalOp (.dotTyped l r o a b opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb =>
        let product := Tile.dot batch (M := M) (K := K) (N := N)
          ⟨fun i => FloatDType.cast l .real (va.data i)⟩
          ⟨fun i => FloatDType.cast r .real (vb.data i)⟩
        some ⟨fun i => FloatDType.cast .real o (product.data i)⟩)) := by
  simp

@[local simp] private theorem evalOp_dotAcc_l (l r o : FloatDType) {batch : TileShape} {M K N : Nat}
    (a : Op l.toTileDType (batch ++ [M, K])) (b : Op r.toTileDType (batch ++ [K, N]))
    (c : Op o.toTileDType (batch ++ [M, N])) (opts : DotOptions) (s : BlockState) :
    evalOp (.dotAcc l r o a b c opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb => (evalOp c s).bind (fun vc =>
        let product := Tile.dot batch (M := M) (K := K) (N := N)
          ⟨fun i => FloatDType.cast l .real (va.data i)⟩
          ⟨fun i => FloatDType.cast r .real (vb.data i)⟩
        some ⟨fun i => FloatDType.cast .real o
          (WithBot.realAdd (product.data i) (FloatDType.cast o .real (vc.data i)))⟩))) := by
  simp [evalOp]

@[local simp 1200] private theorem evalOp_dotAcc_2d (l r o : FloatDType) {M K N : Nat}
    (a : Op l.toTileDType [M, K]) (b : Op r.toTileDType [K, N])
    (c : Op o.toTileDType [M, N]) (opts : DotOptions) (s : BlockState) :
    evalOp (.dotAcc (batch := []) l r o a b c opts) s =
      (evalOp a s).bind (fun va => (evalOp b s).bind (fun vb => (evalOp c s).bind (fun vc =>
        let product := Tile.dot [] (M := M) (K := K) (N := N)
          ⟨fun i => FloatDType.cast l .real (va.data i)⟩
          ⟨fun i => FloatDType.cast r .real (vb.data i)⟩
        some ⟨fun i => FloatDType.cast .real o
          (WithBot.realAdd (product.data i) (FloatDType.cast o .real (vc.data i)))⟩))) :=
  evalOp_dotAcc_l l r o (batch := []) a b c opts s

private theorem evalOp_dotAcc_2d_some (l r o : FloatDType) {M K N : Nat}
    {a : Op l.toTileDType [M, K]} {b : Op r.toTileDType [K, N]} {c : Op o.toTileDType [M, N]}
    {opts : DotOptions} {s : BlockState}
    {va : Tile l.toTileDType [M, K]} {vb : Tile r.toTileDType [K, N]} {vc : Tile o.toTileDType [M, N]}
    (ha : evalOp a s = some va) (hb : evalOp b s = some vb) (hc : evalOp c s = some vc) :
    ∃ v, evalOp (.dotAcc (batch := []) l r o a b c opts) s = some v := by
  have h1 : evalOp (shape := [] ++ [M, K]) a s = some va := ha
  have h2 : evalOp (shape := [] ++ [K, N]) b s = some vb := hb
  have h3 : evalOp (shape := [] ++ [M, N]) c s = some vc := hc
  rw [evalOp_dotAcc_l, h1]; dsimp only [Option.bind]
  rw [h2]; dsimp only [Option.bind]
  rw [h3]; exact ⟨_, rfl⟩

private theorem evalOp_add_dot_castReal_some {M K N : Nat}
    {acc : Op .real [M, N]} {a : Op .real [M, K]} {b : Op .real [K, N]} {s : BlockState}
    {vAcc : Tile .real [M, N]} {va : Tile .real [M, K]} {vb : Tile .real [K, N]}
    (h1 : evalOp acc s = some vAcc) (h2 : evalOp a s = some va) (h3 : evalOp b s = some vb) :
    ∃ v, evalOp (Op.add NumericDType.real Broadcast.nil.consSame.consSame acc
      (a.dot (batch := []) (Op.castFloat .real .real b))) s = some v := by
  have hb : evalOp (Op.castFloat .real .real b) s =
      some ⟨fun i => FloatDType.cast .real .real (vb.data i)⟩ := by
    rw [evalOp_castFloat_real_real, h3]; rfl
  have hDot : evalOp (a.dot (batch := []) (Op.castFloat .real .real b)) s =
      some (Tile.dot [] va ⟨fun i => FloatDType.cast .real .real (vb.data i)⟩) := by
    rw [evalOp_dot_2d, h2]; dsimp only [Option.bind]
    erw [hb]; rfl
  rw [evalOp_add_l, h1]; dsimp only [Option.bind]
  erw [hDot]; exact ⟨_, rfl⟩

@[local simp] private theorem evalOp_intToReal_l {sh : TileShape} (a : Op .int sh) (s : BlockState) :
    evalOp (.intToReal a) s = (evalOp a s).bind (fun va => some (Tile.intToReal va)) := by
  simp

@[local simp] private theorem evalOp_makeBlockPtrDyn_l (r : RegionName) (base : Op .nat [])
    (ps : List Nat) (bs : TileShape) (st offs : List Nat) (s : BlockState) :
    evalOp (.makeBlockPtrDyn r base ps bs st offs) s =
      (evalOp base s).bind (fun vb => some ⟨fun _ =>
        { region := r, baseOffset := vb.data PUnit.unit, parentShape := ps,
          blockShape := bs, strides := st, offsets := offs }⟩) := by
  simp [evalOp]

@[local simp] private theorem evalOp_bitAnd_l {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .nat a) (y : Op .nat b) (s : BlockState) :
    evalOp (.bitAnd bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.bop (· &&& ·) bc vx vy))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_shiftLeft_l {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .nat a) (y : Op .nat b) (s : BlockState) :
    evalOp (.shiftLeft bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.bop (· <<< ·) bc vx vy))) := by
  simp [evalOp]

@[local simp] private theorem evalOp_shiftRight_l {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .nat a) (y : Op .nat b) (s : BlockState) :
    evalOp (.shiftRight bc x y) s =
      (evalOp x s).bind (fun vx => (evalOp y s).bind (fun vy => some (Tile.bop (· >>> ·) bc vx vy))) := by
  simp [evalOp]

/-! ### Fixed-width integer cast simplification helpers -/

private theorem evalOp_intToSigned_64_of_lt {sh : TileShape} (e : Op .int sh) (s : BlockState)
    (v : Tile .int sh) (he : evalOp e s = some v)
    (hRange : ∀ i : TileIndex sh, 0 ≤ v.data i ∧ v.data i < 2 ^ 63) :
    evalOp (Op.intToSigned 64 e) s = some v := by
  simp only [Op.intToSigned, Op.unsignedToInt, Op.intToUnsigned, Op.natToUnsigned,
    evalOp, he, bind, Option.bind_some, Tile.scalar, Tile.select, Tile.cop, Tile.bop,
    IntegralDType.mod, NumericDType.mul, NumericDType.sub, ComparableDType.lt,
    IntegerExpr.same_left, IntegerExpr.same_right]
  apply congrArg some
  apply Tile.ext; intro i
  obtain ⟨h0, hlt⟩ := hRange i
  have hlt64 : v.data i < (2 ^ 64 : Int) := lt_trans hlt (by decide)
  have hmod1 : v.data i % ((2 : Int) ^ 64) = v.data i := Int.emod_eq_of_lt h0 hlt64
  have htoNat : (v.data i).toNat < 2 ^ 63 := by
    have h1 : ((v.data i).toNat : Int) = v.data i := Int.toNat_of_nonneg h0
    have h2 : ((v.data i).toNat : Int) < ((2 ^ 63 : Nat) : Int) := by
      simpa [h1] using hlt
    exact Int.ofNat_lt.mp h2
  have hmod2 : (v.data i).toNat % 2 ^ 64 = (v.data i).toNat :=
    Nat.mod_eq_of_lt (Nat.lt_trans htoNat (by decide))
  have hcond : 2 * (v.data i).toNat < 2 ^ 64 := by
    have hmul : 2 * (v.data i).toNat < 2 * 2 ^ 63 := Nat.mul_lt_mul_of_pos_left htoNat (by decide)
    exact Nat.lt_of_lt_of_le hmul (by decide)
  simp only [hmod1, hmod2, hcond, decide_true, ite_true]
  exact Int.toNat_of_nonneg h0

private theorem evalOp_unsignedToInt_64_of_lt {sh : TileShape} (e : Op .nat sh) (s : BlockState)
    (v : Tile .nat sh) (he : evalOp e s = some v)
    (hRange : ∀ i : TileIndex sh, v.data i < 2 ^ 63) :
    evalOp (Op.unsignedToInt 64 e) s = some ⟨fun i => Int.ofNat (v.data i)⟩ := by
  simp only [Op.unsignedToInt, Op.natToUnsigned, evalOp, he, bind, Option.bind_some,
    Tile.scalar, Tile.select, Tile.cop, Tile.bop, IntegralDType.mod, NumericDType.mul,
    NumericDType.sub, ComparableDType.lt, IntegerExpr.same_left, IntegerExpr.same_right]
  apply congrArg some
  apply Tile.ext; intro i
  have hlt := hRange i
  have hmod : v.data i % 2 ^ 64 = v.data i :=
    Nat.mod_eq_of_lt (Nat.lt_trans hlt (by decide))
  have hcond : 2 * v.data i < 2 ^ 64 := by
    have hmul : 2 * v.data i < 2 * 2 ^ 63 := Nat.mul_lt_mul_of_pos_left hlt (by decide)
    exact Nat.lt_of_lt_of_le hmul (by decide)
  simp only [hmod, hcond, decide_true, ite_true]

private theorem evalOp_intToUnsigned_64_of_lt {sh : TileShape} (e : Op .int sh) (s : BlockState)
    (v : Tile .int sh) (he : evalOp e s = some v)
    (hRange : ∀ i : TileIndex sh, 0 ≤ v.data i ∧ v.data i < 2 ^ 64) :
    evalOp (Op.intToUnsigned 64 e) s = some ⟨fun i => (v.data i).toNat⟩ := by
  simp only [Op.intToUnsigned, evalOp, he, bind, Option.bind_some, Tile.scalar, Tile.bop,
    IntegralDType.mod, IntegerExpr.same_left, IntegerExpr.same_right]
  apply congrArg some
  apply Tile.ext; intro i
  obtain ⟨h0, hlt⟩ := hRange i
  change (v.data i % (2 ^ 64 : Int)).toNat = (v.data i).toNat
  rw [Int.emod_eq_of_lt h0 hlt]

private theorem evalOp_natToUnsigned_64_of_lt {sh : TileShape} (e : Op .nat sh) (s : BlockState)
    (v : Tile .nat sh) (he : evalOp e s = some v)
    (hRange : ∀ i : TileIndex sh, v.data i < 2 ^ 64) :
    evalOp (Op.natToUnsigned 64 e) s = some v := by
  simp only [Op.natToUnsigned, evalOp, he, bind, Option.bind_some, Tile.scalar, Tile.bop,
    IntegralDType.mod, IntegerExpr.same_left, IntegerExpr.same_right]
  apply congrArg some
  apply Tile.ext; intro i
  exact Nat.mod_eq_of_lt (hRange i)

private theorem evalOp_boolToInt {sh : TileShape} (e : Op .bool sh) (s : BlockState)
    (v : Tile .bool sh) (he : evalOp e s = some v) :
    evalOp (Op.boolToInt e) s = some ⟨fun i => if v.data i then (1 : Int) else 0⟩ := by
  simp only [Op.boolToInt, evalOp, he, bind, Option.bind_some, Tile.select, Tile.scalar]

@[local simp] private theorem evalOp_remap_l {dt : TileDType} {sh out : TileShape}
    (map : TileIndex out → TileIndex sh) (e : Op dt sh) (s : BlockState) :
    evalOp (.remap out map e) s = (evalOp e s).bind (fun v => some (Tile.remap map v)) := by
  simp [evalOp]

@[local simp] private theorem safeAt_remap_l {dt : TileDType} {sh out : TileShape}
    (map : TileIndex out → TileIndex sh) (e : Op dt sh) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (.remap out map e) ↔ Op.SafeAt bounds s e := by
  simp [Op.SafeAt]

@[local simp] private theorem safeAt_boolToInt {sh : TileShape}
    (e : Op .bool sh) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.boolToInt e) ↔ Op.SafeAt bounds s e := by
  simp [Op.boolToInt, Op.SafeAt]

@[local simp] private theorem safeAt_truncDiv {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .int a) (y : Op .int b) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.truncDiv bc x y) ↔ (Op.SafeAt bounds s x ∧ Op.SafeAt bounds s y) := by
  simp only [Op.truncDiv, Op.SafeAt]
  tauto

@[local simp] private theorem safeAt_truncMod {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .int a) (y : Op .int b) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.truncMod bc x y) ↔ (Op.SafeAt bounds s x ∧ Op.SafeAt bounds s y) := by
  simp only [Op.truncMod, Op.SafeAt, safeAt_truncDiv]
  tauto

@[local simp] private theorem safeAt_tritonDiv_nat {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .nat a) (y : Op .nat b) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.tritonDiv IntegralDType.nat bc x y) ↔
      (Op.SafeAt bounds s x ∧ Op.SafeAt bounds s y) := by
  simp [Op.tritonDiv, Op.SafeAt]

@[local simp] private theorem safeAt_tritonMod_nat {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .nat a) (y : Op .nat b) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.tritonMod IntegralDType.nat bc x y) ↔
      (Op.SafeAt bounds s x ∧ Op.SafeAt bounds s y) := by
  simp [Op.tritonMod, Op.SafeAt]

@[local simp] private theorem safeAt_tritonDiv_int {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .int a) (y : Op .int b) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.tritonDiv IntegralDType.int bc x y) ↔
      (Op.SafeAt bounds s x ∧ Op.SafeAt bounds s y) := by
  simp [Op.tritonDiv, safeAt_truncDiv]

@[local simp] private theorem safeAt_tritonMod_int {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .int a) (y : Op .int b) (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.tritonMod IntegralDType.int bc x y) ↔
      (Op.SafeAt bounds s x ∧ Op.SafeAt bounds s y) := by
  simp [Op.tritonMod, safeAt_truncMod]

private theorem mul_lt_of_lt_cdiv {k K BK : Nat} (hBK : 0 < BK) (hk : k < cdiv K BK) :
    k * BK < K := by
  unfold cdiv at hk
  have h1 : (k + 1) * BK ≤ K + BK - 1 := by
    have := Nat.mul_le_mul_right BK (Nat.succ_le_of_lt hk)
    exact le_trans this (Nat.div_mul_le_self (K + BK - 1) BK)
  have h2 : k * BK + BK ≤ K + BK - 1 := by
    simpa [Nat.succ_mul] using h1
  omega

private theorem evalOp_load_ptr_maskOther_forall {dt : TileDType} {sh : TileShape}
    (ptr : Op .ptr sh) (mk : Op .bool sh) (other : Op dt sh) (pad : PaddingOption)
    (readDom : WriteFootprint) (s : BlockState)
    (pv : Tile .ptr sh) (mv : Tile .bool sh) (ov : Tile dt sh)
    (hpSafe : ptr.SafeAt (fun _ => 0) s) (hmSafe : mk.SafeAt (fun _ => 0) s)
    (hoSafe : other.SafeAt (fun _ => 0) s)
    (hp : evalOp ptr s = some pv) (hm : evalOp mk s = some mv) (ho : evalOp other s = some ov)
    (hIn : ∀ i : TileIndex sh, mv.data i = Bool.true → readDom (pv.data i)) :
    ∃ v, evalOp (.load dt (.ptr ptr) (.maskOther mk other) pad) s = some v ∧
         ∀ m, (∀ r o, readDom (r, o) → m r o = s.mem r o) →
           evalOp (.load dt (.ptr ptr) (.maskOther mk other) pad) { s with mem := m } = some v := by
  obtain ⟨v, h0, _⟩ := evalOp_load_ptr_maskOther_withMem ptr mk other pad readDom s s.mem pv mv ov
    hpSafe hmSafe hoSafe hp hm ho (fun _ _ _ => rfl) hIn
  refine ⟨v, h0, fun m hAg => ?_⟩
  obtain ⟨v', h0', hm'⟩ := evalOp_load_ptr_maskOther_withMem ptr mk other pad readDom s m pv mv ov
    hpSafe hmSafe hoSafe hp hm ho hAg hIn
  have hv : v' = v := Option.some.inj (h0'.symm.trans h0)
  exact hv ▸ hm'

private theorem stepStmt_assign_forall {dt : TileDType} {sh : TileShape}
    (name : RegName) (e : Op dt sh) (s : BlockState) (v : Tile dt sh)
    (he : evalOp e s = some v) (hSafe : e.SafeAt (fun _ => 0) s) :
    stepStmt (.assign dt sh name e) s = some (s.setReg name dt sh v) ∧
    ∀ m, stepStmt (.assign dt sh name e) { s with mem := m } =
      some ({ s.setReg name dt sh v with mem := m }) :=
  ⟨(stepStmt_assign_pair name e s s.mem v he hSafe).1,
   fun m => (stepStmt_assign_pair name e s m v he hSafe).2⟩

private theorem evalOp_truncDiv_nat_scalar (x y : Op .int []) (s : BlockState) (a b : Nat)
    (hx : evalOp x s = some (Tile.scalar (Int.ofNat a)))
    (hy : evalOp y s = some (Tile.scalar (Int.ofNat b))) :
    evalOp (Op.truncDiv Broadcast.nil x y) s = some (Tile.scalar (Int.ofNat (a / b))) := by
  rw [eval_truncDiv_of_eq Broadcast.nil x y s _ _ hx hy]
  apply congrArg some; apply Tile.ext; intro u; cases u
  simp only [Tile.bop, Tile.scalar]
  exact Int.ofNat_tdiv a b

private theorem evalOp_truncMod_nat_scalar (x y : Op .int []) (s : BlockState) (a b : Nat)
    (hx : evalOp x s = some (Tile.scalar (Int.ofNat a)))
    (hy : evalOp y s = some (Tile.scalar (Int.ofNat b))) :
    evalOp (Op.truncMod Broadcast.nil x y) s = some (Tile.scalar (Int.ofNat (a % b))) := by
  rw [eval_truncMod_of_eq Broadcast.nil x y s _ _ hx hy]
  apply congrArg some; apply Tile.ext; intro u; cases u
  simp only [Tile.bop, Tile.scalar]
  exact Int.ofNat_tmod a b

private theorem evalOp_int_cdiv_scalar (x d : Op .int []) (s : BlockState) (X B : Nat)
    (hx : evalOp x s = some (Tile.scalar (Int.ofNat X)))
    (hd : evalOp d s = some (Tile.scalar (Int.ofNat B))) (hB : 0 < B) :
    evalOp (Op.add NumericDType.int Broadcast.nil
      (Op.tritonDiv IntegralDType.int Broadcast.nil x d)
      (Op.ne ComparableDType.int Broadcast.nil
        (Op.tritonMod IntegralDType.int Broadcast.nil x d) (Op.constInt 0)).boolToInt) s =
      some (Tile.scalar (Int.ofNat (cdiv X B))) := by
  have hdiv : evalOp (Op.tritonDiv IntegralDType.int Broadcast.nil x d) s =
      some (Tile.scalar (Int.ofNat (X / B))) :=
    evalOp_truncDiv_nat_scalar x d s X B hx hd
  have hmod : evalOp (Op.tritonMod IntegralDType.int Broadcast.nil x d) s =
      some (Tile.scalar (Int.ofNat (X % B))) :=
    evalOp_truncMod_nat_scalar x d s X B hx hd
  have hb : evalOp (Op.ne ComparableDType.int Broadcast.nil
      (Op.tritonMod IntegralDType.int Broadcast.nil x d) (Op.constInt 0)).boolToInt s =
      some ⟨fun _ => if decide (Int.ofNat (X % B) ≠ 0) then (1 : Int) else 0⟩ :=
    evalOp_boolToInt _ s (Tile.scalar (decide (Int.ofNat (X % B) ≠ 0))) (by
      rw [evalOp_ne_l, hmod]; simp only [evalOp_constInt_l]; rfl)
  simp only [evalOp_add_l, hdiv, hb, Option.bind_some]
  apply congrArg some; apply Tile.ext; intro u; cases u
  simp only [Tile.bop, NumericDType.add, Tile.scalar, cdiv_eq_div_add_rem hB]
  by_cases h0 : X % B = 0
  · simp [h0]
  · have hne : Int.ofNat (X % B) ≠ 0 := Int.ofNat_ne_zero.mpr h0
    rw [if_pos h0, decide_eq_true hne, if_pos rfl]
    simp only [Int.ofNat_eq_natCast, Nat.cast_add, Nat.cast_one]

/-- Pure opaque-FP `if ACTIVATION == "leaky_relu": accumulator = leaky_relu(accumulator)` step. -/
private theorem stepStmt_leakyRelu_pair (BM BN : Nat) (act : String) (s : BlockState)
    (m : RegionName → Nat → MemCell) (vAcc : Tile .real [BM, BN])
    (hAcc : s.regs .real [BM, BN] "accumulator" = some vAcc) :
    ∃ s' vAcc',
      stepStmt (Stmt.ifThen (Op.constBool (act == "leaky_relu"))
        [Stmt.assign .real [BM, BN] "__veritile_jit_control_0" (Op.ref .real [BM, BN] "accumulator"),
         Stmt.assign .real [BM, BN] "__veritile_jit_control_1"
           ((Op.ge ComparableDType.real Broadcast.scalarR
               (Op.ref .real [BM, BN] "__veritile_jit_control_0") (Op.const 0)).where
             (Op.ref .real [BM, BN] "__veritile_jit_control_0")
             (Op.mul NumericDType.real Broadcast.scalarL (Op.const 1e-2)
               (Op.ref .real [BM, BN] "__veritile_jit_control_0"))),
         Stmt.assign .real [BM, BN] "accumulator"
           (Op.ref .real [BM, BN] "__veritile_jit_control_1")]) s = some s' ∧
      stepStmt (Stmt.ifThen (Op.constBool (act == "leaky_relu"))
        [Stmt.assign .real [BM, BN] "__veritile_jit_control_0" (Op.ref .real [BM, BN] "accumulator"),
         Stmt.assign .real [BM, BN] "__veritile_jit_control_1"
           ((Op.ge ComparableDType.real Broadcast.scalarR
               (Op.ref .real [BM, BN] "__veritile_jit_control_0") (Op.const 0)).where
             (Op.ref .real [BM, BN] "__veritile_jit_control_0")
             (Op.mul NumericDType.real Broadcast.scalarL (Op.const 1e-2)
               (Op.ref .real [BM, BN] "__veritile_jit_control_0"))),
         Stmt.assign .real [BM, BN] "accumulator"
           (Op.ref .real [BM, BN] "__veritile_jit_control_1")]) { s with mem := m } =
        some { s' with mem := m } ∧
      s'.mem = s.mem ∧ s'.pids = s.pids ∧ s'.numPids = s.numPids ∧ s'.undef = s.undef ∧
      s'.regs .real [BM, BN] "accumulator" = some vAcc' ∧
      (∀ dt sh nm, nm ≠ "__veritile_jit_control_0" → nm ≠ "__veritile_jit_control_1" →
        nm ≠ "accumulator" → s'.regs dt sh nm = s.regs dt sh nm) := by
  by_cases hAct : (act == "leaky_relu") = Bool.true
  · let t0 := s.setReg "__veritile_jit_control_0" .real [BM, BN] vAcc
    let v1 : Tile .real [BM, BN] :=
      Tile.select (Tile.cop ComparableDType.real.ge Broadcast.scalarR vAcc (Tile.scalar (some (0 : ℝ))))
        vAcc (Tile.bop NumericDType.real.mul Broadcast.scalarL (Tile.scalar (some (1e-2 : ℝ))) vAcc)
    let t1 := t0.setReg "__veritile_jit_control_1" .real [BM, BN] v1
    let t2 := t1.setReg "accumulator" .real [BM, BN] v1
    have ⟨hA, hA'⟩ := stepStmt_assign_pair "__veritile_jit_control_0"
      (Op.ref .real [BM, BN] "accumulator") s m vAcc (by simp [hAcc]) (by simp [Op.SafeAt])
    have ⟨hB, hB'⟩ := stepStmt_assign_pair "__veritile_jit_control_1"
      ((Op.ge ComparableDType.real Broadcast.scalarR
          (Op.ref .real [BM, BN] "__veritile_jit_control_0") (Op.const 0)).where
        (Op.ref .real [BM, BN] "__veritile_jit_control_0")
        (Op.mul NumericDType.real Broadcast.scalarL (Op.const 1e-2)
          (Op.ref .real [BM, BN] "__veritile_jit_control_0"))) t0 m v1
      (by simp [t0, v1]) (by simp [Op.SafeAt])
    have ⟨hC, hC'⟩ := stepStmt_assign_pair "accumulator"
      (Op.ref .real [BM, BN] "__veritile_jit_control_1") t1 m v1 (by simp [t1]) (by simp [Op.SafeAt])
    refine ⟨t2, v1, ?_, ?_, rfl, rfl, rfl, rfl, by simp [t2], ?_⟩
    · rw [stepStmt]; simp only [evalOp_constBool_l]
      change (if (act == "leaky_relu") then _ else _) = _
      rw [if_pos hAct]
      rw [stepStmts.cons_some hA, stepStmts.cons_some hB, stepStmts.cons_some hC, stepStmts.nil]
    · rw [stepStmt]; simp only [evalOp_constBool_l]
      change (if (act == "leaky_relu") then _ else _) = _
      rw [if_pos hAct]
      rw [stepStmts.cons_some hA', stepStmts.cons_some hB', stepStmts.cons_some hC', stepStmts.nil]
    · intro dt sh nm h0 h1 h2
      simp [t2, t1, t0, h0, h1, h2]
  · refine ⟨s, vAcc, ?_, ?_, rfl, rfl, rfl, rfl, hAcc, fun _ _ _ _ _ _ => rfl⟩
    · rw [stepStmt]; simp [hAct]
    · rw [stepStmt]; simp [hAct]

/-- Persistent outer `forRangeInt` loop (step 1): each iteration `j` writes only inside `tileOwn j`,
reads only inside `readDom`, and `tileOwn j` is disjoint from `readDom`. Proves both write
containment inside `⋃_{cur ≤ j < stop} tileOwn j` and exact output agreement on every cell in
`P ∪ ⋃_{cur ≤ j < stop} tileOwn j` when initial memories agree on `readDom` and `P`. -/
private theorem evalOp_broadcast_castFloat_const (d : FloatDType) (c : ℝ) (sh : TileShape)
    (s : BlockState) :
    evalOp ((Op.castFloat .real d (Op.const c)).broadcast sh) s =
      some ⟨fun _ => FloatDType.cast .real d (some c)⟩ := by
  simp only [evalOp_broadcast_l]
  rw [evalOp_castFloat]
  unfold evalOp
  rfl

private theorem safeAt_broadcast_castFloat_const (d : FloatDType) (c : ℝ) (sh : TileShape)
    (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s ((Op.castFloat .real d (Op.const c)).broadcast sh) := by
  simp only [Op.SafeAt]
  exact (safeAt_castFloat bounds s .real d (Op.const c)).symm ▸ (by simp [Op.SafeAt])

private theorem evalOp_intRequire_ne_zero (e : Op .int []) (s : BlockState) (n : Nat)
    (he : evalOp e s = some (Tile.scalar (Int.ofNat n))) (hn : 0 < n) :
    evalOp ((Op.ne ComparableDType.int Broadcast.nil e (Op.constInt 0)).intRequire e) s =
      some (Tile.scalar (Int.ofNat n)) := by
  simp only [evalOp_intRequire_l, evalOp_ne_l, he, evalOp_constInt_l, Option.bind_some,
    TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true, Tile.cop,
    ComparableDType.ne, Tile.scalar]
  simp [Nat.ne_of_gt hn]

@[local simp] private theorem safeAt_intShiftRight {a b out : TileShape}
    (bc : Broadcast a b out) (lhs : Op .int a) (rhs : Op .nat b)
    (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.intShiftRight bc lhs rhs) ↔
      Op.SafeAt bounds s lhs ∧ Op.SafeAt bounds s rhs := by
  simp [Op.intShiftRight, Op.SafeAt]

private theorem evalOp_intBitAnd_intShiftRight_const {a b : TileShape} {d : Nat} {ds : TileShape}
    (w : Nat) (bc : Broadcast a b (d :: ds)) (lhs : Op .int a) (rhs : Op .nat b) (c : Int)
    (s : BlockState) (vl : Tile .int a) (vr : Tile .nat b)
    (hl : evalOp lhs s = some vl) (hr : evalOp rhs s = some vr) :
    ∃ v : Tile .int (d :: ds),
      evalOp (Op.unsignedToInt w
        (Op.bitAnd Broadcast.scalarR
          (Op.intToUnsigned w (Op.intShiftRight bc lhs rhs))
          (Op.intToUnsigned w (Op.constInt c)))) s = some v := by
  have h1 : evalOp (Op.intShiftRight bc lhs rhs) s =
      some ⟨fun i => vl.data (bc.leftIndex i) >>> vr.data (bc.rightIndex i)⟩ := by
    rw [eval_intShiftRight]; simp [hl, hr]
  change ∃ v, evalOp (Op.intBitAnd w Broadcast.scalarR (Op.intShiftRight bc lhs rhs) (Op.constInt c)) s = some v
  rw [eval_intBitAnd]
  simp [h1, evalOp_constInt_l]

@[local simp] private theorem safeAt_intToUnsigned (w : Nat) {sh : TileShape} (e : Op .int sh)
    (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.intToUnsigned w e) ↔ Op.SafeAt bounds s e := by
  simp [Op.intToUnsigned, Op.SafeAt]

@[local simp] private theorem safeAt_natToUnsigned (w : Nat) {sh : TileShape} (e : Op .nat sh)
    (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.natToUnsigned w e) ↔ Op.SafeAt bounds s e := by
  simp [Op.natToUnsigned, Op.SafeAt]

@[local simp] private theorem safeAt_unsignedToInt (w : Nat) {sh : TileShape} (e : Op .nat sh)
    (bounds : RegionBounds) (s : BlockState) :
    Op.SafeAt bounds s (Op.unsignedToInt w e) ↔ Op.SafeAt bounds s e := by
  simp only [Op.unsignedToInt, Op.SafeAt, safeAt_natToUnsigned]
  tauto

private theorem uint64_sub_eq {a b : Nat} (hle : b ≤ a) (ha : a < 2 ^ 64) :
    (a + 18446744073709551616 - b) % 18446744073709551616 = a - b := by
  have h1 : a + 18446744073709551616 - b = (a - b) + 18446744073709551616 := by omega
  rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]

private theorem evalOp_natRequire_ne_zero (e : Op .nat []) (s : BlockState) (n : Nat)
    (he : evalOp e s = some (Tile.scalar n)) (hn : 0 < n) :
    evalOp ((Op.ne ComparableDType.nat Broadcast.nil e (Op.constNat 0)).natRequire e) s =
      some (Tile.scalar n) := by
  simp [he, Nat.ne_of_gt hn]

private theorem evalOp_natRequire_ge (x y : Op .nat []) (s : BlockState) (a b : Nat)
    (hx : evalOp x s = some (Tile.scalar a)) (hy : evalOp y s = some (Tile.scalar b)) (h : b ≤ a) :
    evalOp ((Op.ge ComparableDType.nat Broadcast.nil x y).natRequire
      (Op.sub NumericDType.nat Broadcast.nil x y)) s =
      some (Tile.scalar (a - b)) := by
  simp only [evalOp_natRequire_l, evalOp_ge_l, evalOp_sub, hx, hy, Option.bind_some,
    TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true, Tile.cop, ComparableDType.ge,
    Tile.scalar, h, decide_true, ite_true]
  rfl

/-! ## Section 1: Row 10 — `dequantize_matmul` -/

namespace Row10DequantizeMatmul

open VeriTile.Bench.Repairs.DequantizeMatmul.TypedSource

/-- Per-program owned output footprint for `dequantize_matmul` over 2D grid
`[cdiv K BLOCK_SIZE_K, cdiv N BLOCK_SIZE_N]`. -/
def own (fpb_ptr : RegionName) (K N stride_fpbk stride_fpbn BN BK : Nat)
    (idx : GridIndex ⟨[cdiv K BK, cdiv N BN]⟩) : WriteFootprint :=
  fun a =>
    a.1 = fpb_ptr ∧
    ∃ ik : Fin BK, ∃ jn : Fin BN,
      idx.toPids 0 * BK + ik.val < K ∧
      idx.toPids 1 * BN + jn.val < N ∧
      a.2 = (idx.toPids 0 * BK + ik.val) * stride_fpbk +
            (idx.toPids 1 * BN + jn.val) * stride_fpbn

/-- Tight per-program read domain for `dequantize_matmul`: only the `(k_block, n_block)` tile of
`b_ptr` and the `n_block` slice of `b_scale_ptr`. -/
def readDom (b_ptr b_scale_ptr : RegionName)
    (K N stride_bk stride_bn stride_scale BN BK : Nat)
    (idx : GridIndex ⟨[cdiv K BK, cdiv N BN]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = b_ptr ∧
      ∃ ik : Fin BK, ∃ jn : Fin BN,
        idx.toPids 0 * BK + ik.val < K ∧
        idx.toPids 1 * BN + jn.val < N ∧
        a.2 = (idx.toPids 0 * BK + ik.val) * stride_bk +
              (idx.toPids 1 * BN + jn.val) * stride_bn) ∨
    (a.1 = b_scale_ptr ∧
      ∃ jn : Fin BN,
        idx.toPids 1 * BN + jn.val < N ∧
        a.2 = (idx.toPids 1 * BN + jn.val) * stride_scale)

/-- `dequantize_matmul`'s quoted kernel projects cleanly through `toAlgorithm?`. -/
theorem dequantize_matmul_toAlgorithm_ok
    (b_ptr b_scale_ptr fpb_ptr : RegionName)
    (K N stride_bk stride_bn stride_scale stride_fpbk stride_fpbn BN BK : Nat) :
    let ck := dequantizeKernel b_ptr b_scale_ptr fpb_ptr
      K N stride_bk stride_bn stride_scale stride_fpbk stride_fpbn BN BK
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  simp [dequantizeKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]

/-- In-bounds write footprint for `dequantize_matmul`: every active write targets `fpb_ptr`
strictly below `stride2DExtent K N stride_fpbk stride_fpbn`. -/
theorem dequantize_matmul_foot_inBounds (fpb_ptr : RegionName)
    (K N stride_fpbk stride_fpbn BN BK : Nat)
    (hStrides : Valid2DStrides K N stride_fpbk stride_fpbn) :
    ∀ idx r o, own fpb_ptr K N stride_fpbk stride_fpbn BN BK idx (r, o) →
      r = fpb_ptr ∧ o < stride2DExtent K N stride_fpbk stride_fpbn := by
  intro idx r o ⟨hr, _, _, hk, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho]; exact hStrides.offset_lt hk hn⟩

/-- Full structural opaque-FP contract for `dequantize_matmul` directly on
`DequantizeMatmul.TypedSource.dequantizeKernel.toAlgKernel`. -/

theorem dequantize_matmul_structural
    (b_ptr b_scale_ptr fpb_ptr : RegionName)
    (K N stride_bk stride_bn stride_scale stride_fpbk stride_fpbn BN BK : Nat)
    (hStrides : Valid2DStrides K N stride_fpbk stride_fpbn)
    (s : BlockState) :
    GridStructural
      (dequantizeKernel b_ptr b_scale_ptr fpb_ptr
        K N stride_bk stride_bn stride_scale stride_fpbk stride_fpbn BN BK).toAlgKernel
      ⟨[cdiv K BK, cdiv N BN]⟩
      (own fpb_ptr K N stride_fpbk stride_fpbn BN BK)
      (readDom b_ptr b_scale_ptr K N stride_bk stride_bn stride_scale BN BK)
      s ∧
    (∀ idx r o, own fpb_ptr K N stride_fpbk stride_fpbn BN BK idx (r, o) →
      r = fpb_ptr ∧ o < stride2DExtent K N stride_fpbk stride_fpbn) := by
  refine ⟨?_, dequantize_matmul_foot_inBounds fpb_ptr K N stride_fpbk stride_fpbn BN BK hStrides⟩
  have hLayout : Layout2DInjective K N stride_fpbk stride_fpbn := hStrides.toLayout
  apply GridStructural.ofProgram
  · intro st idx _ _
    set st0 := st.withGridIndex idx
    set pk := idx.toPids 0
    set pn := idx.toPids 1
    have hst0_p0 : st0.pids 0 = pk := by
      exact BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_succ 1⟩
    have hst0_p1 : st0.pids 1 = pn := by
      exact BlockState.withGridIndex_pids_in_rank st idx ⟨1, Nat.lt_succ_self 1⟩
    let ck := dequantizeKernel b_ptr b_scale_ptr fpb_ptr
      K N stride_bk stride_bn stride_scale stride_fpbk stride_fpbn BN BK
    change ProgramStructural ck.toAlgKernel
      (own fpb_ptr K N stride_fpbk stride_fpbn BN BK idx)
      (readDom b_ptr b_scale_ptr K N stride_bk stride_bn stride_scale BN BK idx) st0
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom b_ptr b_scale_ptr K N stride_bk stride_bn stride_scale BN BK idx (r, o) →
          m r o = st0.mem r o) →
        ∃ F F', exec ck.toAlgKernel st0 = some F ∧
          exec ck.toAlgKernel { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own fpb_ptr K N stride_fpbk stride_fpbn BN BK idx) st0 F ∧
          ∀ r o, own fpb_ptr K N stride_fpbk stride_fpbn BN BK idx (r, o) →
            F'.mem r o = F.mem r o := by
      intro m hAgree
      unfold exec ck dequantizeKernel
      simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
      have hPidK : evalOp (Op.programId 0).castNatToInt st0 =
          some (Tile.scalar (Int.ofNat pk)) := by
        simp only [evalOp_castNatToInt_l, evalOp_programId, hst0_p0, Option.bind_some]; rfl
      let s1 := st0.setReg "k_block_idx" .int [] (Tile.scalar (Int.ofNat pk))
      have hPidN : evalOp (Op.programId 1).castNatToInt s1 =
          some (Tile.scalar (Int.ofNat pn)) := by
        simp only [evalOp_castNatToInt_l, evalOp_programId, s1, BlockState.setReg, hst0_p1,
          Option.bind_some]; rfl
      let s2 := s1.setReg "n_block_idx" .int [] (Tile.scalar (Int.ofNat pn))
      let s3 := s2.setReg "offs_k" .nat [BK] (Tile.vec fun i => i.val)
      let s4 := s3.setReg "offs_n" .nat [BN] (Tile.vec fun i => i.val)
      let bOffsV : Tile .int [BK, BN] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
        (Int.ofNat pk * Int.ofNat BK + Int.ofNat ik.val) * Int.ofNat stride_bk +
        (Int.ofNat pn * Int.ofNat BN + Int.ofNat jn.val) * Int.ofNat stride_bn⟩
      let s5 := s4.setReg "b_offs" .int [BK, BN] bOffsV
      let fpbOffsV : Tile .int [BK, BN] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
        (Int.ofNat pk * Int.ofNat BK + Int.ofNat ik.val) * Int.ofNat stride_fpbk +
        (Int.ofNat pn * Int.ofNat BN + Int.ofNat jn.val) * Int.ofNat stride_fpbn⟩
      let s6 := s5.setReg "fpb_offs" .int [BK, BN] fpbOffsV
      let bsOffsV : Tile .int [1, BN] := ⟨fun ⟨_, ⟨jn, _⟩⟩ =>
        (Int.ofNat pn * Int.ofNat BN + Int.ofNat jn.val) * Int.ofNat stride_scale⟩
      let s7 := s6.setReg "bs_offs" .int [1, BN] bsOffsV
      let nMaskV : Tile .bool [1, BN] := ⟨fun ⟨_, ⟨jn, _⟩⟩ =>
        decide (Int.ofNat pn * Int.ofNat BN + Int.ofNat jn.val < Int.ofNat N)⟩
      let s8 := s7.setReg "n_mask" .bool [1, BN] nMaskV
      let maskV : Tile .bool [BK, BN] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
        decide (Int.ofNat pk * Int.ofNat BK + Int.ofNat ik.val < Int.ofNat K) &&
        decide (Int.ofNat pn * Int.ofNat BN + Int.ofNat jn.val < Int.ofNat N)⟩
      let s9 := s8.setReg "mask" .bool [BK, BN] maskV
      have hOffB : evalOp (Op.castIntToNat (Op.ref .int [BK, BN] "b_offs")) s9 =
          some ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
            (pk * BK + ik.val) * stride_bk + (pn * BN + jn.val) * stride_bn⟩ := by
        simp only [evalOp, s9, s8, s7, s6, s5, BlockState.setReg, bOffsV, bind]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩
        cases u; simp only [Int.ofNat_eq_natCast]; norm_cast
      have hMask9 : evalOp (Op.ref .bool [BK, BN] "mask") s9 = some maskV := by
        simp [s9, BlockState.setReg]
      obtain ⟨vIntB, hLoadB, hLoadB'⟩ :=
        evalOp_load_region_maskOther_withMem (Region.cast b_ptr)
          (Op.castIntToNat (Op.ref .int [BK, BN] "b_offs"))
          (Op.ref .bool [BK, BN] "mask")
          (Op.broadcast (Op.constInt 0) [BK, BN]) .zero
          (readDom b_ptr b_scale_ptr K N stride_bk stride_bn stride_scale BN BK idx)
          s9 m _ maskV ⟨fun _ => (0 : Int)⟩
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          hOffB hMask9 (by simp only [evalOp, bind, Option.bind_some, Tile.scalar])
          (by simpa [s9, s8, s7, s6, s5, s4, s3, s2, s1] using hAgree)
          (by
            intro ⟨ik, ⟨jn, u⟩⟩ hact
            cases u
            simp only [maskV, Bool.and_eq_true, decide_eq_true_eq, Int.ofNat_eq_natCast] at hact
            have hk : pk * BK + ik.val < K := by exact_mod_cast hact.1
            have hn : pn * BN + jn.val < N := by exact_mod_cast hact.2
            left
            refine ⟨by cases b_ptr; rfl, ik, jn, hk, hn, rfl⟩)
      let s10 := s9.setReg "int_b" .int [BK, BN] vIntB
      have hOffBS : evalOp (Op.castIntToNat (Op.ref .int [1, BN] "bs_offs")) s10 =
          some ⟨fun ⟨_, ⟨jn, _⟩⟩ => (pn * BN + jn.val) * stride_scale⟩ := by
        simp only [evalOp, s10, s9, s8, s7, BlockState.setReg, bsOffsV, bind]
        apply congrArg some; apply Tile.ext; intro ⟨i0, ⟨jn, u⟩⟩
        cases u; simp only [Int.ofNat_eq_natCast]; norm_cast
      have hNMask10 : evalOp (Op.ref .bool [1, BN] "n_mask") s10 = some nMaskV := by
        simp [s10, s9, s8, BlockState.setReg]
      obtain ⟨vScaleB, hLoadBS, hLoadBS'⟩ :=
        evalOp_load_region_maskOther_withMem (b_scale_ptr : Region .real)
          (Op.castIntToNat (Op.ref .int [1, BN] "bs_offs"))
          (Op.ref .bool [1, BN] "n_mask")
          (Op.broadcast (Op.const 0.0) [1, BN]) .zero
          (readDom b_ptr b_scale_ptr K N stride_bk stride_bn stride_scale BN BK idx)
          s10 m _ nMaskV ⟨fun _ => some (0.0 : ℝ)⟩
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          hOffBS hNMask10 (by simp only [evalOp, bind, Option.bind_some, Tile.scalar])
          (by simpa [s10, s9, s8, s7, s6, s5, s4, s3, s2, s1] using hAgree)
          (by
            intro ⟨i0, ⟨jn, u⟩⟩ hact
            cases u
            simp only [nMaskV, decide_eq_true_eq, Int.ofNat_eq_natCast] at hact
            have hn : pn * BN + jn.val < N := by exact_mod_cast hact
            right
            exact ⟨rfl, jn, hn, rfl⟩)
      let s11 := s10.setReg "scale_b" .real [1, BN] vScaleB
      have hOffFPB : evalOp (Op.castIntToNat (Op.ref .int [BK, BN] "fpb_offs")) s11 =
          some ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
            (pk * BK + ik.val) * stride_fpbk + (pn * BN + jn.val) * stride_fpbn⟩ := by
        simp only [evalOp, s11, s10, s9, s8, s7, s6, BlockState.setReg, fpbOffsV, bind]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩
        cases u; simp only [Int.ofNat_eq_natCast]; norm_cast
      have hMask11 : evalOp (Op.ref .bool [BK, BN] "mask") s11 = some maskV := by
        simp [s11, s10, s9, BlockState.setReg]
      have hVal11 : evalOp (Op.mul NumericDType.real Broadcast.nil.consSame.consR
          (Op.intToReal (Op.ref .int [BK, BN] "int_b"))
          (Op.ref .real [1, BN] "scale_b")) s11 =
          some (Tile.bop NumericDType.real.mul Broadcast.nil.consSame.consR
            (Tile.intToReal vIntB) vScaleB) := by
        simp [s11, s10, BlockState.setReg]
      obtain ⟨F, F', hStore, hStore', hW, hEq⟩ :=
        stepStmt_store_region_mask_structural (fpb_ptr : Region .real)
          (Op.castIntToNat (Op.ref .int [BK, BN] "fpb_offs"))
          (Op.mul NumericDType.real Broadcast.nil.consSame.consR
            (Op.intToReal (Op.ref .int [BK, BN] "int_b"))
            (Op.ref .real [1, BN] "scale_b"))
          (Op.ref .bool [BK, BN] "mask")
          (own fpb_ptr K N stride_fpbk stride_fpbn BN BK idx)
          s11 m _ _ maskV
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          hOffFPB hVal11 hMask11
          (by
            intro ⟨ik, ⟨jn, u⟩⟩ hact
            cases u
            simp only [maskV, Bool.and_eq_true, decide_eq_true_eq, Int.ofNat_eq_natCast] at hact
            have hk : pk * BK + ik.val < K := by exact_mod_cast hact.1
            have hn : pn * BN + jn.val < N := by exact_mod_cast hact.2
            exact ⟨rfl, ik, jn, hk, hn, rfl⟩)
          (by
            intro r o ⟨hr, ik, jn, hklt, hnlt, ho⟩
            refine ⟨⟨ik, ⟨jn, PUnit.unit⟩⟩, ?_, hr.symm, ho.symm⟩
            simp only [maskV, Bool.and_eq_true, decide_eq_true_eq, Int.ofNat_eq_natCast]
            exact ⟨by exact_mod_cast hklt, by exact_mod_cast hnlt⟩)
      have ⟨hS1, hS1'⟩ := stepStmt_assign_pair "k_block_idx" (Op.programId 0).castNatToInt st0 m
        (Tile.scalar (Int.ofNat pk)) hPidK (by simp [Op.SafeAt])
      have ⟨hS2, hS2'⟩ := stepStmt_assign_pair "n_block_idx" (Op.programId 1).castNatToInt s1 m
        (Tile.scalar (Int.ofNat pn)) hPidN (by simp [Op.SafeAt])
      have hS3 : stepStmt (Stmt.assign .nat [BK] "offs_k" (Op.arange BK)) s2 = some s3 := by
        rw [stepStmt]; simp [s3]
      have hS3' : stepStmt (Stmt.assign .nat [BK] "offs_k" (Op.arange BK)) { s2 with mem := m } =
          some { s3 with mem := m } := by
        rw [stepStmt]; simp [s3, BlockState.setReg]
      have hS4 : stepStmt (Stmt.assign .nat [BN] "offs_n" (Op.arange BN)) s3 = some s4 := by
        rw [stepStmt]; simp [s4]
      have hS4' : stepStmt (Stmt.assign .nat [BN] "offs_n" (Op.arange BN)) { s3 with mem := m } =
          some { s4 with mem := m } := by
        rw [stepStmt]; simp [s4, BlockState.setReg]
      have hEvalBOffs : evalOp
          (Op.add NumericDType.int Broadcast.nil.consL.consR
            (Op.mul NumericDType.int Broadcast.scalarR
              (Op.add NumericDType.int Broadcast.scalarL
                (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k_block_idx")
                  (Op.constInt (Int.ofNat BK)))
                (Op.expandDim (shape := [BK]) 1 (Op.ref .nat [BK] "offs_k")).castNatToInt)
              (Op.constInt (Int.ofNat stride_bk)))
            (Op.mul NumericDType.int Broadcast.scalarR
              (Op.add NumericDType.int Broadcast.scalarL
                (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "n_block_idx")
                  (Op.constInt (Int.ofNat BN)))
                (Op.expandDim (shape := [BN]) 0 (Op.ref .nat [BN] "offs_n")).castNatToInt)
              (Op.constInt (Int.ofNat stride_bn)))) s4 = some bOffsV := by
        simp [s4, s3, s2, s1]
        apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
      have hEvalFPBOffs : evalOp
          (Op.add NumericDType.int Broadcast.nil.consL.consR
            (Op.mul NumericDType.int Broadcast.scalarR
              (Op.add NumericDType.int Broadcast.scalarL
                (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k_block_idx")
                  (Op.constInt (Int.ofNat BK)))
                (Op.expandDim (shape := [BK]) 1 (Op.ref .nat [BK] "offs_k")).castNatToInt)
              (Op.constInt (Int.ofNat stride_fpbk)))
            (Op.mul NumericDType.int Broadcast.scalarR
              (Op.add NumericDType.int Broadcast.scalarL
                (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "n_block_idx")
                  (Op.constInt (Int.ofNat BN)))
                (Op.expandDim (shape := [BN]) 0 (Op.ref .nat [BN] "offs_n")).castNatToInt)
              (Op.constInt (Int.ofNat stride_fpbn)))) s5 = some fpbOffsV := by
        simp [s5, s4, s3, s2, s1]
        apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
      have hEvalBSOffs : evalOp
          (Op.mul NumericDType.int Broadcast.scalarR
            (Op.add NumericDType.int Broadcast.scalarL
              (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "n_block_idx")
                (Op.constInt (Int.ofNat BN)))
              (Op.expandDim (shape := [BN]) 0 (Op.ref .nat [BN] "offs_n")).castNatToInt)
            (Op.constInt (Int.ofNat stride_scale))) s6 = some bsOffsV := by
        simp [s6, s5, s4, s3, s2, s1]
        apply Tile.ext; intro ⟨i0, ⟨jn, u⟩⟩; cases u; rfl
      have hEvalNMask : evalOp
          (Op.lt ComparableDType.int Broadcast.scalarR
            (Op.add NumericDType.int Broadcast.scalarL
              (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "n_block_idx")
                (Op.constNat BN).castNatToInt)
              (Op.expandDim (shape := [BN]) 0 (Op.ref .nat [BN] "offs_n")).castNatToInt)
            (Op.constNat N).castNatToInt) s7 = some nMaskV := by
        simp [s7, s6, s5, s4, s3, s2, s1]
        apply Tile.ext; intro ⟨i0, ⟨jn, u⟩⟩; cases u; rfl
      have hEvalMask : evalOp
          (Op.boolAnd Broadcast.nil.consL.consR
            (Op.lt ComparableDType.int Broadcast.scalarR
              (Op.add NumericDType.int Broadcast.scalarL
                (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k_block_idx")
                  (Op.constNat BK).castNatToInt)
                (Op.expandDim (shape := [BK]) 1 (Op.ref .nat [BK] "offs_k")).castNatToInt)
              (Op.constNat K).castNatToInt)
            (Op.ref .bool [1, BN] "n_mask")) s8 = some maskV := by
        simp [s8, s7, s6, s5, s4, s3, s2, s1]
        apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
      have ⟨hS5, hS5'⟩ := stepStmt_assign_pair "b_offs" _ s4 m bOffsV hEvalBOffs (by simp [Op.SafeAt])
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "fpb_offs" _ s5 m fpbOffsV hEvalFPBOffs (by simp [Op.SafeAt])
      have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "bs_offs" _ s6 m bsOffsV hEvalBSOffs (by simp [Op.SafeAt])
      have ⟨hS8, hS8'⟩ := stepStmt_assign_pair "n_mask" _ s7 m nMaskV hEvalNMask (by simp [Op.SafeAt])
      have ⟨hS9, hS9'⟩ := stepStmt_assign_pair "mask" _ s8 m maskV hEvalMask (by simp [Op.SafeAt])
      have ⟨hS10, hS10'⟩ := stepStmt_assign_eq_pair "int_b" _ s9 m vIntB hLoadB hLoadB'
      have ⟨hS11, hS11'⟩ := stepStmt_assign_eq_pair "scale_b" _ s10 m vScaleB hLoadBS hLoadBS'
      refine ⟨F, F', ?_, ?_, ?_, hEq⟩
      · rw [stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
            stepStmts.cons_some hS4]
        erw [stepStmts.cons_some hS5, stepStmts.cons_some hS6,
            stepStmts.cons_some hS7, stepStmts.cons_some hS8, stepStmts.cons_some hS9]
        rw [stepStmts.cons_some hS10, stepStmts.cons_some hS11, stepStmts.cons_some hStore,
            stepStmts.nil]
      · rw [stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
            stepStmts.cons_some hS4']
        erw [stepStmts.cons_some hS5', stepStmts.cons_some hS6',
            stepStmts.cons_some hS7', stepStmts.cons_some hS8', stepStmts.cons_some hS9']
        rw [stepStmts.cons_some hS10', stepStmts.cons_some hS11', stepStmts.cons_some hStore',
            stepStmts.nil]
      · simpa [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1] using hW
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne ⟨r, o⟩
      ⟨_, ik₁, jn₁, hk₁, hn₁, ho₁⟩ ⟨_, ik₂, jn₂, hk₂, hn₂, ho₂⟩
    have hrc := hLayout _ _ _ _ hk₁ hn₁ hk₂ hn₂ (ho₁.symm.trans ho₂)
    have hpk := (block_coord_inj ik₁.isLt ik₂.isLt hrc.1).1
    have hpn := (block_coord_inj jn₁.isLt jn₂.isLt hrc.2).1
    exact hne (grid2_ext hpk hpn)

end Row10DequantizeMatmul

/-! ## Section 2: Row 6 — `matmul_tma` -/

namespace Row6MatmulTma

open VeriTile.Bench.TritonBenchG.MatmulTma.FPValue

/-- Per-program owned output footprint for single-tile `matmul_tma` over grid `⟨[1, 1]⟩`:
the `[BLOCK_M, BLOCK_N]` tile of `p.c` addressed via strides `(p.cRow, p.cColumn)`. -/
def own (p : Parameters) (_ : GridIndex ⟨[1, 1]⟩) : WriteFootprint :=
  fun a =>
    a.1 = p.c ∧
    ∃ im : Fin p.blockRows, ∃ jn : Fin p.blockColumns,
      a.2 = im.val * p.cRow + jn.val * p.cColumn

/-- Tight per-program read domain for single-tile `matmul_tma`: only the `[BLOCK_M, BLOCK_K]`
block of `p.a` and the `[BLOCK_K, BLOCK_N]` block of `p.b`. -/
def readDom (p : Parameters) (_ : GridIndex ⟨[1, 1]⟩) : WriteFootprint :=
  fun a =>
    (a.1 = p.a ∧
      ∃ im : Fin p.blockRows, ∃ ik : Fin p.blockInner,
        a.2 = im.val * p.aRow + ik.val * p.aInner) ∨
    (a.1 = p.b ∧
      ∃ ik : Fin p.blockInner, ∃ jn : Fin p.blockColumns,
        a.2 = ik.val * p.bInner + jn.val * p.bColumn)

/-- `matmul_tma`'s quoted `FPValue.source` kernel projects cleanly through `toAlgorithm?`. -/
theorem matmul_tma_toAlgorithm_ok (p : Parameters) (half : Bool) :
    let ck := source p half
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases half <;> simp [source, typedKernel, outputDType, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, Except.bind, bind]

/-- In-bounds write footprint for single-tile `matmul_tma`: under `Valid2DStrides` and bounded
block extents (`p.blockRows ≤ p.rows`, `p.blockColumns ≤ p.columns`), every write targets `p.c`
strictly below `stride2DExtent p.rows p.columns p.cRow p.cColumn`. -/
theorem matmul_tma_foot_inBounds (p : Parameters)
    (hStrides : Valid2DStrides p.rows p.columns p.cRow p.cColumn)
    (hBR : p.blockRows ≤ p.rows) (hBC : p.blockColumns ≤ p.columns) :
    ∀ idx r o, own p idx (r, o) →
      r = p.c ∧ o < stride2DExtent p.rows p.columns p.cRow p.cColumn := by
  intro idx r o ⟨hr, im, jn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho]; exact hStrides.offset_lt (Nat.lt_of_lt_of_le im.isLt hBR) (Nat.lt_of_lt_of_le jn.isLt hBC)⟩

/-- Full structural opaque-FP contract for `matmul_tma` directly on `FPValue.source.toAlgKernel`
over launch grid `⟨[1, 1]⟩` (matching `matmul_tma_load_store[(1, 1)]`). -/

theorem matmul_tma_structural (p : Parameters) (half : Bool)
    (hStrides : Valid2DStrides p.rows p.columns p.cRow p.cColumn)
    (hBR : p.blockRows ≤ p.rows) (hBC : p.blockColumns ≤ p.columns) (s : BlockState) :
    GridStructural (source p half).toAlgKernel ⟨[1, 1]⟩ (own p) (readDom p) s ∧
    (∀ idx r o, own p idx (r, o) →
      r = p.c ∧ o < stride2DExtent p.rows p.columns p.cRow p.cColumn) := by
  refine ⟨?_, matmul_tma_foot_inBounds p hStrides hBR hBC⟩
  apply GridStructural.ofProgram
  · intro st idx _ _
    set st0 := st.withGridIndex idx
    let ck := source p half
    change ProgramStructural ck.toAlgKernel (own p idx) (readDom p idx) st0
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom p idx (r, o) → m r o = st0.mem r o) →
        ∃ F F', exec ck.toAlgKernel st0 = some F ∧
          exec ck.toAlgKernel { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own p idx) st0 F ∧
          ∀ r o, own p idx (r, o) → F'.mem r o = F.mem r o := by
      intro m hAgree
      let aBp : BlockPtr :=
        { region := p.a, baseOffset := 0, parentShape := [p.rows, p.inner],
          blockShape := [p.blockRows, p.blockInner], strides := [p.aRow, p.aInner], offsets := [0, 0] }
      let bBp : BlockPtr :=
        { region := p.b, baseOffset := 0, parentShape := [p.inner, p.columns],
          blockShape := [p.blockInner, p.blockColumns], strides := [p.bInner, p.bColumn], offsets := [0, 0] }
      let cBp : BlockPtr :=
        { region := p.c, baseOffset := 0, parentShape := [p.rows, p.columns],
          blockShape := [p.blockRows, p.blockColumns], strides := [p.cRow, p.cColumn], offsets := [0, 0] }
      let s1 := st0.setReg "a_block_ptr" .blockPtr [p.blockRows, p.blockInner] ⟨fun _ => aBp⟩
      let s2 := s1.setReg "b_block_ptr" .blockPtr [p.blockInner, p.blockColumns] ⟨fun _ => bBp⟩
      let s3 := s2.setReg "c_block_ptr" .blockPtr [p.blockRows, p.blockColumns] ⟨fun _ => cBp⟩
      have hS1 : stepStmt (Stmt.assign .blockPtr [p.blockRows, p.blockInner] "a_block_ptr"
          (.makeBlockPtrDyn p.a (.constNat 0) [p.rows, p.inner] [p.blockRows, p.blockInner]
            [p.aRow, p.aInner] [0, 0])) st0 = some s1 := by
        rw [stepStmt]; simp [s1, aBp]
      have hS1' : stepStmt (Stmt.assign .blockPtr [p.blockRows, p.blockInner] "a_block_ptr"
          (.makeBlockPtrDyn p.a (.constNat 0) [p.rows, p.inner] [p.blockRows, p.blockInner]
            [p.aRow, p.aInner] [0, 0])) { st0 with mem := m } = some { s1 with mem := m } := by
        rw [stepStmt]; simp [s1, aBp, BlockState.setReg]
      have hS2 : stepStmt (Stmt.assign .blockPtr [p.blockInner, p.blockColumns] "b_block_ptr"
          (.makeBlockPtrDyn p.b (.constNat 0) [p.inner, p.columns] [p.blockInner, p.blockColumns]
            [p.bInner, p.bColumn] [0, 0])) s1 = some s2 := by
        rw [stepStmt]; simp [s2, bBp]
      have hS2' : stepStmt (Stmt.assign .blockPtr [p.blockInner, p.blockColumns] "b_block_ptr"
          (.makeBlockPtrDyn p.b (.constNat 0) [p.inner, p.columns] [p.blockInner, p.blockColumns]
            [p.bInner, p.bColumn] [0, 0])) { s1 with mem := m } = some { s2 with mem := m } := by
        rw [stepStmt]; simp [s2, bBp, BlockState.setReg]
      have hS3 : stepStmt (Stmt.assign .blockPtr [p.blockRows, p.blockColumns] "c_block_ptr"
          (.makeBlockPtrDyn p.c (.constNat 0) [p.rows, p.columns] [p.blockRows, p.blockColumns]
            [p.cRow, p.cColumn] [0, 0])) s2 = some s3 := by
        rw [stepStmt]; simp [s3, cBp]
      have hS3' : stepStmt (Stmt.assign .blockPtr [p.blockRows, p.blockColumns] "c_block_ptr"
          (.makeBlockPtrDyn p.c (.constNat 0) [p.rows, p.columns] [p.blockRows, p.blockColumns]
            [p.cRow, p.cColumn] [0, 0])) { s2 with mem := m } = some { s3 with mem := m } := by
        rw [stepStmt]; simp [s3, cBp, BlockState.setReg]
      -- Load a
      obtain ⟨vA, hLoadA, hLoadA'⟩ :=
        evalOp_load_blockPtr_none_withMem
          (Op.ref .blockPtr [p.blockRows, p.blockInner] "a_block_ptr") [] .unspecified
          (readDom p idx) s3 m ⟨fun _ => aBp⟩
          (by simp [Op.SafeAt]) (by simp [s3, s2, s1])
          (by simpa [s3, s2, s1] using hAgree)
          (by
            intro ⟨im, ⟨ik, u⟩⟩ _
            cases u
            left
            refine ⟨rfl, im, ik, ?_⟩
            simp [aBp, TileShape.indexToList])
      let s4 := s3.setReg "a" .fp16 [p.blockRows, p.blockInner] vA
      -- Load b
      obtain ⟨vB, hLoadB, hLoadB'⟩ :=
        evalOp_load_blockPtr_none_withMem
          (Op.ref .blockPtr [p.blockInner, p.blockColumns] "b_block_ptr") [] .unspecified
          (readDom p idx) s4 m ⟨fun _ => bBp⟩
          (by simp [Op.SafeAt]) (by simp [s4, s3, s2])
          (by simpa [s4, s3, s2, s1] using hAgree)
          (by
            intro ⟨ik, ⟨jn, u⟩⟩ _
            cases u
            right
            refine ⟨rfl, ik, jn, ?_⟩
            simp [bBp, TileShape.indexToList])
      let s5 := s4.setReg "b" .fp16 [p.blockInner, p.blockColumns] vB
      -- Dot
      let prodV := Tile.dot [] (M := p.blockRows) (K := p.blockInner) (N := p.blockColumns)
        ⟨fun i => FloatDType.cast .fp16 .real (vA.data i)⟩
        ⟨fun i => FloatDType.cast .fp16 .real (vB.data i)⟩
      let cV : Tile .fp32 [p.blockRows, p.blockColumns] :=
        ⟨fun i => FloatDType.cast .real .fp32 (prodV.data i)⟩
      let s6 := s5.setReg "c" .fp32 [p.blockRows, p.blockColumns] cV
      have hS4 : stepStmt (Stmt.assign .fp16 [p.blockRows, p.blockInner] "a"
          (.load .fp16 (.blockPtr (.ref .blockPtr [p.blockRows, p.blockInner] "a_block_ptr") [])
            .none .unspecified)) s3 = some s4 := by
        rw [stepStmt]; simp [hLoadA, s4]
      have hS4' : stepStmt (Stmt.assign .fp16 [p.blockRows, p.blockInner] "a"
          (.load .fp16 (.blockPtr (.ref .blockPtr [p.blockRows, p.blockInner] "a_block_ptr") [])
            .none .unspecified)) { s3 with mem := m } =
          some { s4 with mem := m } := by
        rw [stepStmt]; simp [hLoadA', s4, BlockState.setReg]
      have hS5 : stepStmt (Stmt.assign .fp16 [p.blockInner, p.blockColumns] "b"
          (.load .fp16 (.blockPtr (.ref .blockPtr [p.blockInner, p.blockColumns] "b_block_ptr") [])
            .none .unspecified)) s4 = some s5 := by
        rw [stepStmt]; simp [hLoadB, s5]
      have hS5' : stepStmt (Stmt.assign .fp16 [p.blockInner, p.blockColumns] "b"
          (.load .fp16 (.blockPtr (.ref .blockPtr [p.blockInner, p.blockColumns] "b_block_ptr") [])
            .none .unspecified)) { s4 with mem := m } =
          some { s5 with mem := m } := by
        rw [stepStmt]; simp [hLoadB', s5, BlockState.setReg]
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "c"
          (.dotTyped .fp16 .fp16 .fp32 (batch := [])
            (.ref .fp16 [p.blockRows, p.blockInner] "a")
            (.ref .fp16 [p.blockInner, p.blockColumns] "b")) s5 m cV
          (by rw [evalOp_dotTyped_l]; simp [s5, s4, cV, prodV])
          (by rw [safeAt_dotTyped]; simp [Op.SafeAt])
      cases half
      · unfold exec ck source typedKernel outputDType
        simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
          FloatDType.toTileDType, Except.bind, bind]
        obtain ⟨F, F', hStore, hStore', hW, hEq⟩ :=
          stepStmt_store_blockPtr_none_structural
            (Op.ref .blockPtr [p.blockRows, p.blockColumns] "c_block_ptr") []
            (.castFloat .fp32 .fp32 (.withPrecision .fp32 .fp32
              (.ref .fp32 [p.blockRows, p.blockColumns] "c")))
            (own p idx) s6 m ⟨fun _ => cBp⟩ ⟨fun i => FloatDType.cast .fp32 .fp32 (cV.data i)⟩
            (by simp [Op.SafeAt]) (by rw [safeAt_castFloat, safeAt_withPrecision]; simp [Op.SafeAt])
            (by simp [s6, s5, s4, s3]) (by rw [evalOp_castFloat, evalOp_withPrecision_l]; simp [s6])
            (by
              intro ⟨im, ⟨jn, u⟩⟩ _
              cases u
              refine ⟨rfl, im, jn, ?_⟩
              simp [cBp, TileShape.indexToList])
            (by
              intro r o ⟨hr, im, jn, ho⟩
              refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, rfl, hr.symm, ?_⟩
              simp only [cBp, TileShape.indexToList, BlockPtr.address_2d_zero_offsets, Nat.zero_add]
              exact ho.symm)
        simp only [FloatDType.toTileDType] at hStore hStore'
        refine ⟨F, F', ?_, ?_, ?_, hEq⟩
        · rw [stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
              stepStmts.cons_some hS4, stepStmts.cons_some hS5]
          have hS6r : stepStmt (Stmt.assign .fp32 [p.blockRows, p.blockColumns] "c"
              (.dotTyped .fp16 .fp16 .fp32 (batch := [])
                (.ref .fp16 [p.blockRows, p.blockInner] "a")
                (.ref .fp16 [p.blockInner, p.blockColumns] "b"))) s5 = some s6 := hS6
          rw [stepStmts.cons_some hS6r]
          conv_lhs => unfold stepStmts
          rw [stepStmt]; simp [stepStmts.cons_some hStore]
        · rw [stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
              stepStmts.cons_some hS4', stepStmts.cons_some hS5']
          have hS6r' : stepStmt (Stmt.assign .fp32 [p.blockRows, p.blockColumns] "c"
              (.dotTyped .fp16 .fp16 .fp32 (batch := [])
                (.ref .fp16 [p.blockRows, p.blockInner] "a")
                (.ref .fp16 [p.blockInner, p.blockColumns] "b"))) { s5 with mem := m } =
              some { s6 with mem := m } := hS6'
          rw [stepStmts.cons_some hS6r']
          conv_lhs => unfold stepStmts
          rw [stepStmt]; simp [stepStmts.cons_some hStore']
        · simpa [s6, s5, s4, s3, s2, s1] using hW
      · unfold exec ck source typedKernel outputDType
        simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
          FloatDType.toTileDType, Except.bind, bind, ite_true, decide_true]
        let c16V : Tile .fp16 [p.blockRows, p.blockColumns] :=
          ⟨fun i => FloatDType.cast .fp32 .fp16 (cV.data i)⟩
        let s7 := s6.setReg "c" .fp16 [p.blockRows, p.blockColumns] c16V
        have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "c"
            (.castFloat .fp32 .fp16 (.withPrecision .fp32 .fp32
              (.ref .fp32 [p.blockRows, p.blockColumns] "c"))) s6 m c16V
            (by rw [evalOp_castFloat, evalOp_withPrecision_l]; simp [s6, c16V])
            (by rw [safeAt_castFloat, safeAt_withPrecision]; simp [Op.SafeAt])
        obtain ⟨F, F', hStore, hStore', hW, hEq⟩ :=
          stepStmt_store_blockPtr_none_structural
            (Op.ref .blockPtr [p.blockRows, p.blockColumns] "c_block_ptr") []
            (.castFloat .fp16 .fp16 (.withPrecision .fp16 .fp32
              (.ref .fp16 [p.blockRows, p.blockColumns] "c")))
            (own p idx) s7 m ⟨fun _ => cBp⟩ ⟨fun i => FloatDType.cast .fp16 .fp16 (c16V.data i)⟩
            (by simp [Op.SafeAt]) (by rw [safeAt_castFloat, safeAt_withPrecision]; simp [Op.SafeAt])
            (by simp [s7, s6, s5, s4, s3]) (by rw [evalOp_castFloat, evalOp_withPrecision_l]; simp [s7])
            (by
              intro ⟨im, ⟨jn, u⟩⟩ _
              cases u
              refine ⟨rfl, im, jn, ?_⟩
              simp [cBp, TileShape.indexToList])
            (by
              intro r o ⟨hr, im, jn, ho⟩
              refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, rfl, hr.symm, ?_⟩
              simp only [cBp, TileShape.indexToList, BlockPtr.address_2d_zero_offsets, Nat.zero_add]
              exact ho.symm)
        simp only [FloatDType.toTileDType] at hStore hStore'
        refine ⟨F, F', ?_, ?_, ?_, hEq⟩
        · rw [stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
              stepStmts.cons_some hS4, stepStmts.cons_some hS5]
          have hS6r : stepStmt (Stmt.assign .fp32 [p.blockRows, p.blockColumns] "c"
              (.dotTyped .fp16 .fp16 .fp32 (batch := [])
                (.ref .fp16 [p.blockRows, p.blockInner] "a")
                (.ref .fp16 [p.blockInner, p.blockColumns] "b"))) s5 = some s6 := hS6
          rw [stepStmts.cons_some hS6r]
          conv_lhs => unfold stepStmts
          have hS7r : stepStmt (Stmt.assign .fp16 [p.blockRows, p.blockColumns] "c"
              (.castFloat .fp32 .fp16 (.withPrecision .fp32 .fp32
                (.ref .fp32 [p.blockRows, p.blockColumns] "c")))) s6 = some s7 := hS7
          rw [stepStmt]; simp [stepStmts.cons_some hS7r, stepStmts.cons_some hStore]
        · rw [stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
              stepStmts.cons_some hS4', stepStmts.cons_some hS5']
          have hS6r' : stepStmt (Stmt.assign .fp32 [p.blockRows, p.blockColumns] "c"
              (.dotTyped .fp16 .fp16 .fp32 (batch := [])
                (.ref .fp16 [p.blockRows, p.blockInner] "a")
                (.ref .fp16 [p.blockInner, p.blockColumns] "b"))) { s5 with mem := m } =
              some { s6 with mem := m } := hS6'
          rw [stepStmts.cons_some hS6r']
          conv_lhs => unfold stepStmts
          have hS7r' : stepStmt (Stmt.assign .fp16 [p.blockRows, p.blockColumns] "c"
              (.castFloat .fp32 .fp16 (.withPrecision .fp32 .fp32
                (.ref .fp32 [p.blockRows, p.blockColumns] "c")))) { s6 with mem := m } =
              some { s7 with mem := m } := hS7'
          rw [stepStmt]; simp [stepStmts.cons_some hS7r', stepStmts.cons_some hStore']
        · simpa [s7, s6, s5, s4, s3, s2, s1] using hW
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne
    exact absurd (grid2_one_eq idx₁ idx₂) hne

end Row6MatmulTma

/-! ## Section 3: Row 7 — `matmul_leakyrelu` -/

namespace Row7MatmulLeakyrelu

open VeriTile.Bench.TritonBenchG.MatmulLeakyrelu.Pasted

/-- Per-program owned output footprint for `matmul_leakyrelu`: the active in-bounds
`[BM, BN]` tile of `c_ptr` at grouped swizzled coordinates `(pid_m, pid_n)`. -/
def own (c_ptr : RegionName) (M N stride_cm stride_cn BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN]⟩) : WriteFootprint :=
  let pid := idx.toPids 0
  let pm := swizzleM2 (cdiv M BM) (cdiv N BN) GM pid
  let pn := swizzleN (cdiv M BM) (cdiv N BN) GM pid
  fun a =>
    a.1 = c_ptr ∧
    ∃ im : Fin BM, ∃ jn : Fin BN,
      pm * BM + im.val < M ∧ pn * BN + jn.val < N ∧
      a.2 = stride_cm * (pm * BM + im.val) + stride_cn * (pn * BN + jn.val)

/-- Tight per-program read domain for `matmul_leakyrelu`: ONLY the `BM` rows
`(pid_m * BM + im) % M` of `a_ptr` and `BN` columns `(pid_n * BN + jn) % N` of `b_ptr`
across `k < K`. On non-tail tiles this is strictly rows `[pid_m*BM, (pid_m+1)*BM)` of `A`
and columns `[pid_n*BN, (pid_n+1)*BN)` of `B`. -/
def readDom (a_ptr b_ptr : RegionName) (M N K stride_am stride_ak stride_bk stride_bn BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN]⟩) : WriteFootprint :=
  let pid := idx.toPids 0
  let pm := swizzleM2 (cdiv M BM) (cdiv N BN) GM pid
  let pn := swizzleN (cdiv M BM) (cdiv N BN) GM pid
  fun a =>
    (a.1 = a_ptr ∧
      ∃ im : Fin BM, ∃ k : Nat, k < K ∧
        a.2 = ((pm * BM + im.val) % M) * stride_am + k * stride_ak) ∨
    (a.1 = b_ptr ∧
      ∃ jn : Fin BN, ∃ k : Nat, k < K ∧
        a.2 = k * stride_bk + ((pn * BN + jn.val) % N) * stride_bn)

/-- `matmul_leakyrelu`'s quoted `originalKernel` projects cleanly through `toAlgorithm?`. -/
theorem matmul_leakyrelu_toAlgorithm_ok (input_dtype : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM : Nat)
    (ACTIVATION : String) :
    let ck := originalKernel input_dtype a_ptr b_ptr c_ptr
      M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM ACTIVATION
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  simp [originalKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]

/-- In-bounds write footprint for `matmul_leakyrelu`: every active write targets `c_ptr`
strictly below `stride2DExtent M N stride_cm stride_cn`. -/
theorem matmul_leakyrelu_foot_inBounds (c_ptr : RegionName)
    (M N stride_cm stride_cn BM BN GM : Nat)
    (hStrides : Valid2DStrides M N stride_cm stride_cn) :
    ∀ idx r o, own c_ptr M N stride_cm stride_cn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N stride_cm stride_cn := by
  intro idx r o ⟨hr, _, _, hm, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho, Nat.mul_comm stride_cm, Nat.mul_comm stride_cn]; exact hStrides.offset_lt hm hn⟩

/-- Full structural opaque-FP contract for `matmul_leakyrelu` directly on
`MatmulLeakyrelu.Pasted.originalKernel.toAlgKernel`. -/

theorem matmul_leakyrelu_structural (input_dtype : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM : Nat)
    (ACTIVATION : String)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK) (hGM : 0 < GM)
    (hStrides : Valid2DStrides M N stride_cm stride_cn)
    (s : BlockState) :
    GridStructural
      (originalKernel input_dtype a_ptr b_ptr c_ptr
        M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM ACTIVATION).toAlgKernel
      ⟨[cdiv M BM * cdiv N BN]⟩
      (own c_ptr M N stride_cm stride_cn BM BN GM)
      (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM)
      s ∧
    (∀ idx r o, own c_ptr M N stride_cm stride_cn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N stride_cm stride_cn) := by
  refine ⟨?_, matmul_leakyrelu_foot_inBounds c_ptr M N stride_cm stride_cn BM BN GM hStrides⟩
  have hLayout : Layout2DInjective M N stride_cm stride_cn := hStrides.toLayout
  have hNM : 0 < cdiv M BM := cdiv_pos hM hBM
  have hNN : 0 < cdiv N BN := cdiv_pos hN hBN
  apply GridStructural.ofProgram
  · intro st idx _ _
    set st0 := st.withGridIndex idx
    set pid := idx.toPids 0
    have hpidLt : pid < cdiv M BM * cdiv N BN := grid1_pid0_lt idx
    have hst0_p0 : st0.pids 0 = pid :=
      BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_one⟩
    let nM := cdiv M BM
    let nN := cdiv N BN
    let npg := GM * nN
    let gid := pid / npg
    let fpm := gid * GM
    let gsm := min (nM - fpm) GM
    let pm := swizzleM2 nM nN GM pid
    let pn := swizzleN nM nN GM pid
    obtain ⟨hnpgPos, hfpmLt, hgsmPos, _⟩ :=
      swizzle_group_bounds hNN hGM hpidLt
    have hfpmLe : fpm ≤ nM := Nat.le_of_lt hfpmLt
    have hpmEq : pm = fpm + (pid % npg) % gsm := rfl
    have hpnEq : pn = (pid % npg) / gsm := rfl
    let ck := originalKernel input_dtype a_ptr b_ptr c_ptr
      M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM ACTIVATION
    change ProgramStructural ck.toAlgKernel
      (own c_ptr M N stride_cm stride_cn BM BN GM idx)
      (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx) st0
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx (r, o) →
          m r o = st0.mem r o) →
        ∃ F F', exec ck.toAlgKernel st0 = some F ∧
          exec ck.toAlgKernel { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own c_ptr M N stride_cm stride_cn BM BN GM idx) st0 F ∧
          ∀ r o, own c_ptr M N stride_cm stride_cn BM BN GM idx (r, o) →
            F'.mem r o = F.mem r o := by
      intro m hAgree
      unfold exec ck originalKernel
      simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
      -- Preamble registers
      let s1 := st0.setReg "pid" .nat [] (Tile.scalar pid)
      let s2 := s1.setReg "num_pid_m" .nat [] (Tile.scalar nM)
      let s3 := s2.setReg "num_pid_n" .nat [] (Tile.scalar nN)
      let s4 := s3.setReg "num_pid_in_group" .nat [] (Tile.scalar npg)
      let s5 := s4.setReg "group_id" .nat [] (Tile.scalar gid)
      let s6 := s5.setReg "first_pid_m" .nat [] (Tile.scalar fpm)
      let s7 := s6.setReg "group_size_m" .nat [] (Tile.scalar gsm)
      let s8 := s7.setReg "pid_m" .nat [] (Tile.scalar pm)
      let s9 := s8.setReg "pid_n" .nat [] (Tile.scalar pn)
      let offAmV : Tile .nat [BM] := Tile.vec fun i => (pm * BM + i.val) % M
      let offBnV : Tile .nat [BN] := Tile.vec fun j => (pn * BN + j.val) % N
      let offKV : Tile .nat [BK] := Tile.vec fun k => k.val
      let s10 := s9.setReg "offs_am" .nat [BM] offAmV
      let s11 := s10.setReg "offs_bn" .nat [BN] offBnV
      let s12 := s11.setReg "offs_k" .nat [BK] offKV
      let aPtrsV (k : Nat) : Tile .ptr [BM, BK] := ⟨fun ⟨im, ⟨ik, _⟩⟩ =>
        (a_ptr, ((pm * BM + im.val) % M) * stride_am + (k * BK + ik.val) * stride_ak)⟩
      let bPtrsV (k : Nat) : Tile .ptr [BK, BN] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
        (b_ptr, (k * BK + ik.val) * stride_bk + ((pn * BN + jn.val) % N) * stride_bn)⟩
      let s13 := s12.setReg "a_ptrs" .ptr [BM, BK] (aPtrsV 0)
      let s14 := s13.setReg "b_ptrs" .ptr [BK, BN] (bPtrsV 0)
      let acc0V : Tile .real [BM, BN] := ⟨fun _ => (0 : WithBot ℝ)⟩
      let s15 := s14.setReg "accumulator" .real [BM, BN] acc0V
      have ⟨hS1, hS1'⟩ := stepStmt_assign_pair "pid" (Op.programId 0) st0 m (Tile.scalar pid)
        (by simp [hst0_p0]) (by simp [Op.SafeAt])
      have ⟨hS2, hS2'⟩ := stepStmt_assign_pair "num_pid_m"
        (Op.div NumericDType.nat Broadcast.nil
          (Op.sub NumericDType.nat Broadcast.nil
            (Op.add NumericDType.nat Broadcast.nil (Op.constNat M) (Op.constNat BM)) (Op.constNat 1))
          (Op.constNat BM)) s1 m (Tile.scalar nM)
        (by simp [nM, cdiv]; rfl) (by simp [Op.SafeAt])
      have ⟨hS3, hS3'⟩ := stepStmt_assign_pair "num_pid_n"
        (Op.div NumericDType.nat Broadcast.nil
          (Op.sub NumericDType.nat Broadcast.nil
            (Op.add NumericDType.nat Broadcast.nil (Op.constNat N) (Op.constNat BN)) (Op.constNat 1))
          (Op.constNat BN)) s2 m (Tile.scalar nN)
        (by simp [nN, cdiv]; rfl) (by simp [Op.SafeAt])
      have ⟨hS4, hS4'⟩ := stepStmt_assign_pair "num_pid_in_group"
        (Op.mul NumericDType.nat Broadcast.nil (Op.constNat GM) (Op.ref .nat [] "num_pid_n"))
        s3 m (Tile.scalar npg) (by simp [s3, npg]; rfl) (by simp [Op.SafeAt])
      have ⟨hS5, hS5'⟩ := stepStmt_assign_pair "group_id"
        (Op.floorDiv IntegralDType.nat Broadcast.nil (Op.ref .nat [] "pid")
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_in_group")
            (Op.constNat 0)).natRequire (Op.ref .nat [] "num_pid_in_group")))
        s4 m (Tile.scalar gid)
        (by
          have hreq := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_pid_in_group") s4 npg
            (by simp [s4]) hnpgPos
          simp only [evalOp_floorDiv_l, evalOp_ref, s4, s3, s2, s1, hreq, Option.bind_some]
          rfl) (by simp [Op.SafeAt])
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "first_pid_m"
        (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "group_id") (Op.constNat GM))
        s5 m (Tile.scalar fpm) (by simp [s5, fpm]; rfl) (by simp [Op.SafeAt])
      have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "group_size_m"
        ((Op.lt ComparableDType.nat Broadcast.nil
            ((Op.ge ComparableDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_m")
              (Op.ref .nat [] "first_pid_m")).natRequire
              (Op.sub NumericDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_m")
                (Op.ref .nat [] "first_pid_m")))
            (Op.constNat GM)).where
          ((Op.ge ComparableDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_m")
            (Op.ref .nat [] "first_pid_m")).natRequire
            (Op.sub NumericDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_m")
              (Op.ref .nat [] "first_pid_m")))
          (Op.constNat GM))
        s6 m (Tile.scalar gsm)
        (by
          have hreq := evalOp_natRequire_ge (Op.ref .nat [] "num_pid_m") (Op.ref .nat [] "first_pid_m")
            s6 nM fpm (by simp [s6, s5, s4, s3, s2]) (by simp [s6]) hfpmLe
          simp only [evalOp_where_l, evalOp_lt_l, hreq, evalOp_constNat, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro u; cases u
          simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, gsm, Nat.min_def]
          by_cases hlt : nM - fpm < GM
          · simp [hlt, Nat.le_of_lt hlt]
          · have hge : GM ≤ nM - fpm := Nat.le_of_not_lt hlt
            by_cases heq : nM - fpm = GM
            · simp [heq]
            · simp [hlt, show ¬ (nM - fpm ≤ GM) by omega])
        (by simp [Op.SafeAt])
      have ⟨hS8, hS8'⟩ := stepStmt_assign_pair "pid_m"
        (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "first_pid_m")
          (Op.mod IntegralDType.nat Broadcast.nil
            (Op.mod IntegralDType.nat Broadcast.nil (Op.ref .nat [] "pid")
              ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_in_group")
                (Op.constNat 0)).natRequire (Op.ref .nat [] "num_pid_in_group")))
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "group_size_m")
              (Op.constNat 0)).natRequire (Op.ref .nat [] "group_size_m"))))
        s7 m (Tile.scalar pm)
        (by
          have hr1 := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_pid_in_group") s7 npg
            (by simp [s7, s6, s5, s4]) hnpgPos
          have hr2 := evalOp_natRequire_ne_zero (Op.ref .nat [] "group_size_m") s7 gsm
            (by simp [s7]) hgsmPos
          simp only [evalOp_add, evalOp_mod_l, evalOp_ref, s7, s6, s5, s4, s3, s2, s1,
            hr1, hr2, Option.bind_some]
          rfl)
        (by simp [Op.SafeAt])
      have ⟨hS9, hS9'⟩ := stepStmt_assign_pair "pid_n"
        (Op.floorDiv IntegralDType.nat Broadcast.nil
          (Op.mod IntegralDType.nat Broadcast.nil (Op.ref .nat [] "pid")
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_in_group")
              (Op.constNat 0)).natRequire (Op.ref .nat [] "num_pid_in_group")))
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "group_size_m")
            (Op.constNat 0)).natRequire (Op.ref .nat [] "group_size_m")))
        s8 m (Tile.scalar pn)
        (by
          have hr1 := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_pid_in_group") s8 npg
            (by simp [s8, s7, s6, s5, s4]) hnpgPos
          have hr2 := evalOp_natRequire_ne_zero (Op.ref .nat [] "group_size_m") s8 gsm
            (by simp [s8, s7]) hgsmPos
          simp only [evalOp_floorDiv_l, evalOp_mod_l, evalOp_ref, s8, s7, s6, s5, s4, s3, s2, s1,
            hr1, hr2, Option.bind_some]
          rfl)
        (by simp [Op.SafeAt])
      have ⟨hS10, hS10'⟩ := stepStmt_assign_pair "offs_am"
        (Op.mod IntegralDType.nat Broadcast.scalarR
          (Op.add NumericDType.nat Broadcast.scalarL
            (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_m") (Op.constNat BM))
            (Op.arange BM))
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat M) (Op.constNat 0)).natRequire
            (Op.constNat M)))
        s9 m offAmV
        (by
          simp [s9, s8, Nat.ne_of_gt hM]
          apply Tile.ext; intro ⟨im, u⟩; cases u; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS11, hS11'⟩ := stepStmt_assign_pair "offs_bn"
        (Op.mod IntegralDType.nat Broadcast.scalarR
          (Op.add NumericDType.nat Broadcast.scalarL
            (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_n") (Op.constNat BN))
            (Op.arange BN))
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat N) (Op.constNat 0)).natRequire
            (Op.constNat N)))
        s10 m offBnV
        (by
          simp [s10, s9, Nat.ne_of_gt hN]
          apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS12, hS12'⟩ := stepStmt_assign_pair "offs_k" (Op.arange BK) s11 m offKV
        (by simp [offKV]) (by simp [Op.SafeAt])
      have ⟨hS13, hS13'⟩ := stepStmt_assign_pair "a_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
          (Op.add NumericDType.nat Broadcast.nil.consL.consR
            (Op.mul NumericDType.nat Broadcast.scalarR
              (Op.expandDim (shape := [BM]) 1 (Op.ref .nat [BM] "offs_am")) (Op.constNat stride_am))
            (Op.mul NumericDType.nat Broadcast.scalarR
              (Op.expandDim (shape := [BK]) 0 (Op.ref .nat [BK] "offs_k")) (Op.constNat stride_ak))))
        s12 m (aPtrsV 0)
        (by
          simp [s12, s11, s10]
          apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
          simp [aPtrsV, offAmV, offKV, Tile.vec, Tile.ptrAdd, NumericDType.add, NumericDType.mul])
        (by simp [Op.SafeAt])
      have ⟨hS14, hS14'⟩ := stepStmt_assign_pair "b_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
          (Op.add NumericDType.nat Broadcast.nil.consL.consR
            (Op.mul NumericDType.nat Broadcast.scalarR
              (Op.expandDim (shape := [BK]) 1 (Op.ref .nat [BK] "offs_k")) (Op.constNat stride_bk))
            (Op.mul NumericDType.nat Broadcast.scalarR
              (Op.expandDim (shape := [BN]) 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat stride_bn))))
        s13 m (bPtrsV 0)
        (by
          simp [s13, s12, s11]
          apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
          simp [bPtrsV, offBnV, offKV, Tile.vec, Tile.ptrAdd, NumericDType.add, NumericDType.mul])
        (by simp [Op.SafeAt])
      have ⟨hS15, hS15'⟩ := stepStmt_assign_pair "accumulator" (Op.full [BM, BN] (Op.const 0))
        s14 m acc0V (by simp [acc0V]; rfl) (by simp [Op.SafeAt])
      -- Read-only K-loop
      let loopInv (k : Nat) (stL : BlockState) : Prop :=
        stL.regs .nat [] "pid_m" = some (Tile.scalar pm) ∧
        stL.regs .nat [] "pid_n" = some (Tile.scalar pn) ∧
        stL.regs .nat [BK] "offs_k" = some offKV ∧
        stL.regs .ptr [BM, BK] "a_ptrs" = some (aPtrsV k) ∧
        stL.regs .ptr [BK, BN] "b_ptrs" = some (bPtrsV k) ∧
        ∃ vAcc, stL.regs .real [BM, BN] "accumulator" = some vAcc
      let loopBody : List Stmt :=
        [Stmt.assign input_dtype.toTileDType [BM, BK] "a"
          (Op.load input_dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [BK]) 0 (Op.ref .nat [BK] "offs_k"))
                  ((Op.ge ComparableDType.nat Broadcast.nil (Op.constNat K)
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))).natRequire
                    (Op.sub NumericDType.nat Broadcast.nil (Op.constNat K)
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))))))
              ((Op.castFloat .real input_dtype (Op.const 0.0)).broadcast [BM, BK]))),
         Stmt.assign input_dtype.toTileDType [BK, BN] "b"
          (Op.load input_dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [BK]) 1 (Op.ref .nat [BK] "offs_k"))
                  ((Op.ge ComparableDType.nat Broadcast.nil (Op.constNat K)
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))).natRequire
                    (Op.sub NumericDType.nat Broadcast.nil (Op.constNat K)
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))))))
              ((Op.castFloat .real input_dtype (Op.const 0.0)).broadcast [BK, BN]))),
         Stmt.assign .real [BM, BN] "accumulator"
          (Op.add NumericDType.real Broadcast.nil.consSame.consSame (Op.ref .real [BM, BN] "accumulator")
            (Op.castFloat .fp32 .real
              (Op.dotTyped input_dtype input_dtype .fp32 (batch := [])
                (Op.ref input_dtype.toTileDType [BM, BK] "a")
                (Op.ref input_dtype.toTileDType [BK, BN] "b")))),
         Stmt.assign .ptr [BM, BK] "a_ptrs"
          (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptrs")
            (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat stride_ak))),
         Stmt.assign .ptr [BK, BN] "b_ptrs"
          (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptrs")
            (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat stride_bk)))]
      obtain ⟨sLoop, hLoop, hLoopMem, hLoopInv, hLoopM⟩ :=
        stepForRangeAux_readonly "k" loopBody
          (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx)
          loopInv (cdiv K BK)
          (by
            intro k stL hk ⟨hpmR, hpnR, hoffKR, haPR, hbPR, vAcc, hAccR⟩
            have hkMulLt : k * BK < K := mul_lt_of_lt_cdiv hBK hk
            have hkMulLe : k * BK ≤ K := Nat.le_of_lt hkMulLt
            let t0 := stL.setReg "k" .nat [] (Tile.scalar k)
            let mkAV : Tile .bool [BM, BK] := ⟨fun ⟨_, ⟨ik, _⟩⟩ => decide (ik.val < K - k * BK)⟩
            let mkBV : Tile .bool [BK, BN] := ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (ik.val < K - k * BK)⟩
            have hEvalMkA : evalOp
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 0 (Op.ref .nat [BK] "offs_k"))
                    ((Op.ge ComparableDType.nat Broadcast.nil (Op.constNat K)
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))).natRequire
                      (Op.sub NumericDType.nat Broadcast.nil (Op.constNat K)
                        (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))))))
                t0 = some mkAV := by
              have hreq := evalOp_natRequire_ge (Op.constNat K)
                (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                t0 K (k * BK) (by simp) (by simp [t0]; rfl) hkMulLe
              simp [t0, hoffKR, hreq]
              apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
              simp [Tile.remap, Tile.cop, ComparableDType.lt, offKV, Tile.vec, mkAV, Broadcast.leftIndex]
            obtain ⟨vA, hLoadA, hLoadAM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [BM, BK] "a_ptrs") _
              ((Op.castFloat .real input_dtype (Op.const 0.0)).broadcast [BM, BK]) .zero
              (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx)
              t0 (aPtrsV k) mkAV ⟨fun _ => FloatDType.cast .real input_dtype (some (0.0 : ℝ))⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (safeAt_broadcast_castFloat_const input_dtype 0.0 [BM, BK] _ t0)
              (by simp [t0, haPR]) hEvalMkA
              (evalOp_broadcast_castFloat_const input_dtype 0.0 [BM, BK] t0)
              (by
                intro ⟨im, ⟨ik, u⟩⟩ hact; cases u
                simp only [mkAV, decide_eq_true_eq] at hact
                left; exact ⟨rfl, im, k * BK + ik.val, by omega, rfl⟩)
            let t1 := t0.setReg "a" input_dtype.toTileDType [BM, BK] vA
            have hEvalMkB : evalOp
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 1 (Op.ref .nat [BK] "offs_k"))
                    ((Op.ge ComparableDType.nat Broadcast.nil (Op.constNat K)
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))).natRequire
                      (Op.sub NumericDType.nat Broadcast.nil (Op.constNat K)
                        (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))))))
                t1 = some mkBV := by
              have hreq := evalOp_natRequire_ge (Op.constNat K)
                (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                t1 K (k * BK) (by simp) (by simp [t1, t0]; rfl) hkMulLe
              simp [t1, t0, hoffKR, hreq]
              apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
              simp [Tile.remap, Tile.cop, ComparableDType.lt, offKV, Tile.vec, mkBV, Broadcast.leftIndex]
            obtain ⟨vB, hLoadB, hLoadBM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [BK, BN] "b_ptrs") _
              ((Op.castFloat .real input_dtype (Op.const 0.0)).broadcast [BK, BN]) .zero
              (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx)
              t1 (bPtrsV k) mkBV ⟨fun _ => FloatDType.cast .real input_dtype (some (0.0 : ℝ))⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (safeAt_broadcast_castFloat_const input_dtype 0.0 [BK, BN] _ t1)
              (by simp [t1, t0, hbPR]) hEvalMkB
              (evalOp_broadcast_castFloat_const input_dtype 0.0 [BK, BN] t1)
              (by
                intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
                simp only [mkBV, decide_eq_true_eq] at hact
                right; exact ⟨rfl, jn, k * BK + ik.val, by omega, rfl⟩)
            let t2 := t1.setReg "b" input_dtype.toTileDType [BK, BN] vB
            let dotV : Tile .fp32 [BM, BN] :=
              let prod := Tile.dot [] (M := BM) (K := BK) (N := BN)
                ⟨fun i => FloatDType.cast input_dtype .real (vA.data i)⟩
                ⟨fun i => FloatDType.cast input_dtype .real (vB.data i)⟩
              ⟨fun i => FloatDType.cast .real .fp32 (prod.data i)⟩
            let vAcc' : Tile .real [BM, BN] :=
              Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame vAcc
                ⟨fun i => FloatDType.cast .fp32 .real (dotV.data i)⟩
            let t3 := t2.setReg "accumulator" .real [BM, BN] vAcc'
            have hEvalAcc : evalOp
                (Op.add NumericDType.real Broadcast.nil.consSame.consSame
                  (Op.ref .real [BM, BN] "accumulator")
                  (Op.castFloat .fp32 .real
                    (Op.dotTyped input_dtype input_dtype .fp32 (batch := [])
                      (Op.ref input_dtype.toTileDType [BM, BK] "a")
                      (Op.ref input_dtype.toTileDType [BK, BN] "b")))) t2 = some vAcc' := by
              have hd : evalOp (Op.castFloat .fp32 .real
                  (Op.dotTyped input_dtype input_dtype .fp32 (batch := [])
                    (Op.ref input_dtype.toTileDType [BM, BK] "a")
                    (Op.ref input_dtype.toTileDType [BK, BN] "b"))) t2 =
                  some ⟨fun i => FloatDType.cast .fp32 .real (dotV.data i)⟩ := by
                rw [evalOp_castFloat, evalOp_dotTyped_l]
                simp [t2, t1, dotV]
              have hAcc2 : evalOp (Op.ref .real [BM, BN] "accumulator") t2 = some vAcc := by
                simp [t2, t1, t0, hAccR]
              rw [evalOp_add, hAcc2]
              change (evalOp (Op.castFloat .fp32 .real
                (Op.dotTyped input_dtype input_dtype .fp32 (batch := [])
                  (Op.ref input_dtype.toTileDType [BM, BK] "a")
                  (Op.ref input_dtype.toTileDType [BK, BN] "b"))) t2).bind _ = _
              rw [hd]; rfl
            have hSafeAcc : Op.SafeAt (fun _ => 0) t2
                (Op.add NumericDType.real Broadcast.nil.consSame.consSame
                  (Op.ref .real [BM, BN] "accumulator")
                  (Op.castFloat .fp32 .real
                    (Op.dotTyped input_dtype input_dtype .fp32 (batch := [])
                      (Op.ref input_dtype.toTileDType [BM, BK] "a")
                      (Op.ref input_dtype.toTileDType [BK, BN] "b")))) := by
              simp only [Op.SafeAt]
              refine ⟨trivial, ?_⟩
              exact (safeAt_castFloat (fun _ => 0) t2 .fp32 .real _).symm ▸
                ((safeAt_dotTyped (fun _ => 0) t2 input_dtype input_dtype .fp32 _ _ _).symm ▸
                  ⟨by simp [Op.SafeAt], by simp [Op.SafeAt]⟩)
            have ⟨hB3, hB3M⟩ := stepStmt_assign_forall "accumulator" _ t2 vAcc' hEvalAcc hSafeAcc
            have hEvalAP : evalOp
                (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptrs")
                  (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat stride_ak)))
                t3 = some (aPtrsV (k + 1)) := by
              simp [t3, t2, t1, t0, haPR]
              apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
              simp only [aPtrsV, Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul, Broadcast.leftIndex]
              exact Prod.ext rfl (by ring)
            have ⟨hB4, hB4M⟩ := stepStmt_assign_forall "a_ptrs" _ t3 (aPtrsV (k + 1))
              hEvalAP (by simp [Op.SafeAt])
            let t4 := t3.setReg "a_ptrs" .ptr [BM, BK] (aPtrsV (k + 1))
            have hEvalBP : evalOp
                (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptrs")
                  (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat stride_bk)))
                t4 = some (bPtrsV (k + 1)) := by
              simp [t4, t3, t2, t1, t0, hbPR]
              apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
              simp only [bPtrsV, Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul, Broadcast.leftIndex]
              exact Prod.ext rfl (by ring)
            have ⟨hB5, hB5M⟩ := stepStmt_assign_forall "b_ptrs" _ t4 (bPtrsV (k + 1))
              hEvalBP (by simp [Op.SafeAt])
            let t5 := t4.setReg "b_ptrs" .ptr [BK, BN] (bPtrsV (k + 1))
            refine ⟨t5, ?_, rfl, ⟨?_, ?_, ?_, ?_, ?_, vAcc', ?_⟩, ?_⟩
            · have hB1 := (stepStmt_assign_eq_pair "a" _ t0 t0.mem vA hLoadA hLoadA).1
              have hB2 := (stepStmt_assign_eq_pair "b" _ t1 t1.mem vB hLoadB hLoadB).1
              exact (stepStmts.cons_some hB1).trans <| (stepStmts.cons_some hB2).trans <|
                (stepStmts.cons_some hB3).trans <| (stepStmts.cons_some hB4).trans <|
                (stepStmts.cons_some hB5).trans stepStmts.nil
            · simp [t5, t4, t3, t2, t1, t0, hpmR]
            · simp [t5, t4, t3, t2, t1, t0, hpnR]
            · simp [t5, t4, t3, t2, t1, t0, hoffKR]
            · simp [t5, t4]
            · simp [t5]
            · simp [t5, t4, t3]
            · intro m' hAg'
              have hB1' := (stepStmt_assign_eq_pair "a" _ t0 m' vA hLoadA
                (hLoadAM m' (by simpa [t0] using hAg'))).2
              have hB2' := (stepStmt_assign_eq_pair "b" _ t1 m' vB hLoadB
                (hLoadBM m' (by simpa [t1, t0] using hAg'))).2
              change stepStmts loopBody { t0 with mem := m' } = some { t5 with mem := m' }
              exact (stepStmts.cons_some hB1').trans <| (stepStmts.cons_some hB2').trans <|
                (stepStmts.cons_some (hB3M m')).trans <| (stepStmts.cons_some (hB4M m')).trans <|
                (stepStmts.cons_some (hB5M m')).trans stepStmts.nil)
          0 s15 (Nat.zero_le _)
          ⟨by simp [s15, s14, s13, s12, s11, s10, s9, s8],
           by simp [s15, s14, s13, s12, s11, s10, s9],
           by simp [s15, s14, s13, s12],
           by simp [s15, s14, s13],
           by simp [s15, s14],
           acc0V, by simp [s15]⟩
      rcases hLoopInv with ⟨hpmL, hpnL, _, _, _, vAccL, hAccL⟩
      -- Activation ifThen
      obtain ⟨sAct, vAccA, hAct, hAct', hActMem, _, _, _, hAccA, hActRegs⟩ :=
        stepStmt_leakyRelu_pair BM BN ACTIVATION sLoop m vAccL hAccL
      have hpmA : sAct.regs .nat [] "pid_m" = some (Tile.scalar pm) := by
        rw [hActRegs .nat [] "pid_m" (by decide) (by decide) (by decide), hpmL]
      have hpnA : sAct.regs .nat [] "pid_n" = some (Tile.scalar pn) := by
        rw [hActRegs .nat [] "pid_n" (by decide) (by decide) (by decide), hpnL]
      -- Epilogue: cast c, offs_cm, offs_cn, c_ptrs, c_mask, store
      let vC : Tile .fp16 [BM, BN] := ⟨fun i => FloatDType.cast .real .fp16 (vAccA.data i)⟩
      let s16 := sAct.setReg "c" .fp16 [BM, BN] vC
      let offCmV : Tile .nat [BM] := Tile.vec fun i => pm * BM + i.val
      let offCnV : Tile .nat [BN] := Tile.vec fun j => pn * BN + j.val
      let s17 := s16.setReg "offs_cm" .nat [BM] offCmV
      let s18 := s17.setReg "offs_cn" .nat [BN] offCnV
      let cPtrsV : Tile .ptr [BM, BN] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        (c_ptr, stride_cm * (pm * BM + im.val) + stride_cn * (pn * BN + jn.val))⟩
      let s19 := s18.setReg "c_ptrs" .ptr [BM, BN] cPtrsV
      let cMaskV : Tile .bool [BM, BN] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        decide (pm * BM + im.val < M) && decide (pn * BN + jn.val < N)⟩
      let s20 := s19.setReg "c_mask" .bool [BM, BN] cMaskV
      have ⟨hS16, hS16'⟩ := stepStmt_assign_pair "c"
        (Op.castFloat .real .fp16 (Op.withPrecision .real .fp32 (Op.ref .real [BM, BN] "accumulator")))
        sAct m vC
        (by rw [evalOp_castFloat, evalOp_withPrecision_l]; simp [hAccA, vC])
        (by rw [safeAt_castFloat, safeAt_withPrecision]; simp [Op.SafeAt])
      have ⟨hS17, hS17'⟩ := stepStmt_assign_pair "offs_cm"
        (Op.add NumericDType.nat Broadcast.scalarL
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_m") (Op.constNat BM))
          (Op.arange BM)) s16 m offCmV
        (by simp [s16, hpmA]; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS18, hS18'⟩ := stepStmt_assign_pair "offs_cn"
        (Op.add NumericDType.nat Broadcast.scalarL
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_n") (Op.constNat BN))
          (Op.arange BN)) s17 m offCnV
        (by simp [s17, s16, hpnA]; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS19, hS19'⟩ := stepStmt_assign_pair "c_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr)
          (Op.add NumericDType.nat Broadcast.nil.consL.consR
            (Op.mul NumericDType.nat Broadcast.scalarL (Op.constNat stride_cm)
              (Op.expandDim (shape := [BM]) 1 (Op.ref .nat [BM] "offs_cm")))
            (Op.mul NumericDType.nat Broadcast.scalarL (Op.constNat stride_cn)
              (Op.expandDim (shape := [BN]) 0 (Op.ref .nat [BN] "offs_cn")))))
        s18 m cPtrsV
        (by
          simp [s18, s17]
          apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp [cPtrsV, offCmV, offCnV, Tile.vec, Tile.ptrAdd, NumericDType.add, NumericDType.mul])
        (by simp [Op.SafeAt])
      have ⟨hS20, hS20'⟩ := stepStmt_assign_pair "c_mask"
        (Op.boolAnd Broadcast.nil.consL.consR
          (Op.lt ComparableDType.nat Broadcast.scalarR
            (Op.expandDim (shape := [BM]) 1 (Op.ref .nat [BM] "offs_cm")) (Op.constNat M))
          (Op.lt ComparableDType.nat Broadcast.scalarR
            (Op.expandDim (shape := [BN]) 0 (Op.ref .nat [BN] "offs_cn")) (Op.constNat N)))
        s19 m cMaskV
        (by
          simp [s19, s18, s17]
          apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp [cMaskV, offCmV, offCnV, Tile.vec, ComparableDType.lt])
        (by simp [Op.SafeAt])
      obtain ⟨F, F', hStore, hStore', hW, _, _, _, _, _, _, _, _, _, hEq⟩ :=
        stepStmt_store_ptr_mask_structural
          (Op.ref .ptr [BM, BN] "c_ptrs") (Op.ref .fp16 [BM, BN] "c") (Op.ref .bool [BM, BN] "c_mask")
          (own c_ptr M N stride_cm stride_cn BM BN GM idx)
          s20 m cPtrsV vC cMaskV
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          (by simp [s20, s19]) (by simp [s20, s19, s18, s17, s16]) (by simp [s20])
          (by
            intro ⟨im, ⟨jn, u⟩⟩ hact; cases u
            simp only [cMaskV, Bool.and_eq_true, decide_eq_true_eq] at hact
            exact ⟨rfl, im, jn, hact.1, hact.2, rfl⟩)
          (by
            intro r o ⟨hr, im, jn, hm, hn, ho⟩
            change pm * BM + im.val < M at hm
            change pn * BN + jn.val < N at hn
            refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, ?_, ?_⟩
            · simp only [cMaskV, hm, hn, decide_true, Bool.and_self]
            · exact Prod.ext hr.symm ho.symm)
      have hLoopStep : stepStmt (Stmt.forRange "k" 0 ((K + BK - 1) / BK) 1 loopBody) s15 =
          some sLoop := by
        rw [stepStmt]; exact hLoop
      have hLoopStep' : stepStmt (Stmt.forRange "k" 0 ((K + BK - 1) / BK) 1 loopBody)
          { s15 with mem := m } = some { sLoop with mem := m } := by
        rw [stepStmt]
        exact hLoopM m (by simpa [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1] using hAgree)
      refine ⟨F, F', ?_, ?_, ?_, hEq⟩
      · rw [stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
            stepStmts.cons_some hS4, stepStmts.cons_some hS5, stepStmts.cons_some hS6,
            stepStmts.cons_some hS7, stepStmts.cons_some hS8, stepStmts.cons_some hS9,
            stepStmts.cons_some hS10, stepStmts.cons_some hS11, stepStmts.cons_some hS12]
        erw [stepStmts.cons_some hS13, stepStmts.cons_some hS14]
        rw [stepStmts.cons_some hS15]
        erw [stepStmts.cons_some hLoopStep]
        rw [stepStmts.cons_some hAct]
        erw [stepStmts.cons_some hS16, stepStmts.cons_some hS17, stepStmts.cons_some hS18,
            stepStmts.cons_some hS19, stepStmts.cons_some hS20, stepStmts.cons_some hStore]
        exact stepStmts.nil
      · rw [stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
            stepStmts.cons_some hS4', stepStmts.cons_some hS5', stepStmts.cons_some hS6',
            stepStmts.cons_some hS7', stepStmts.cons_some hS8', stepStmts.cons_some hS9',
            stepStmts.cons_some hS10', stepStmts.cons_some hS11', stepStmts.cons_some hS12']
        erw [stepStmts.cons_some hS13', stepStmts.cons_some hS14']
        rw [stepStmts.cons_some hS15']
        erw [stepStmts.cons_some hLoopStep']
        rw [stepStmts.cons_some hAct']
        erw [stepStmts.cons_some hS16', stepStmts.cons_some hS17', stepStmts.cons_some hS18',
            stepStmts.cons_some hS19', stepStmts.cons_some hS20', stepStmts.cons_some hStore']
        exact stepStmts.nil
      · intro r o hnot
        have h1 := hW r o hnot
        have h2 : s20.mem r o = st0.mem r o := by
          simp only [s20, s19, s18, s17, s16, BlockState.setReg, hActMem, hLoopMem,
            s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1]
        exact h2.symm.trans h1
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne ⟨r, o⟩
      ⟨_, im₁, jn₁, hm₁, hn₁, ho₁⟩ ⟨_, im₂, jn₂, hm₂, hn₂, ho₂⟩
    dsimp only at ho₁ ho₂ hm₁ hn₁ hm₂ hn₂
    have ho₁' : o = (swizzleM2 (cdiv M BM) (cdiv N BN) GM (idx₁.toPids 0) * BM + im₁.val) * stride_cm +
        (swizzleN (cdiv M BM) (cdiv N BN) GM (idx₁.toPids 0) * BN + jn₁.val) * stride_cn := by
      rw [ho₁]; ring
    have ho₂' : o = (swizzleM2 (cdiv M BM) (cdiv N BN) GM (idx₂.toPids 0) * BM + im₂.val) * stride_cm +
        (swizzleN (cdiv M BM) (cdiv N BN) GM (idx₂.toPids 0) * BN + jn₂.val) * stride_cn := by
      rw [ho₂]; ring
    have hrc := hLayout _ _ _ _ hm₁ hn₁ hm₂ hn₂ (ho₁'.symm.trans ho₂')
    have hpm := (block_coord_inj im₁.isLt im₂.isLt hrc.1).1
    have hpn := (block_coord_inj jn₁.isLt jn₂.isLt hrc.2).1
    have hpid := swizzle2_inj hNN hGM (grid1_pid0_lt idx₁) (grid1_pid0_lt idx₂) hpm hpn
    exact hne (grid1_ext hpid)

end Row7MatmulLeakyrelu

/-! ## Section 4: Row 4 — `matmul_triton_autotune` -/

namespace Row4MatmulTritonAutotune

open VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Pasted

/-- Per-program owned output footprint for `matmul_triton_autotune`. -/
def own (c_ptr : RegionName) (M N stride_cm stride_cn BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN]⟩) : WriteFootprint :=
  Row7MatmulLeakyrelu.own c_ptr M N stride_cm stride_cn BM BN GM idx

/-- Tight per-program read domain for `matmul_triton_autotune`: ONLY the `BM` rows
`(pid_m * BM + im) % M` of `a_ptr` and `BN` columns `(pid_n * BN + jn) % N` of `b_ptr`
across `k < K`. -/
def readDom (a_ptr b_ptr : RegionName) (M N K stride_am stride_ak stride_bk stride_bn BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN]⟩) : WriteFootprint :=
  Row7MatmulLeakyrelu.readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx

/-- `matmul_triton_autotune`'s quoted `originalKernel` projects cleanly through `toAlgorithm?`. -/
theorem matmul_triton_autotune_toAlgorithm_ok (input_dtype : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM : Nat)
    (ACTIVATION : String) :
    let ck := originalKernel input_dtype a_ptr b_ptr c_ptr
      M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM ACTIVATION
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  simp [originalKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]

/-- In-bounds write footprint for `matmul_triton_autotune`: every active write targets `c_ptr`
strictly below `stride2DExtent M N stride_cm stride_cn`. -/
theorem matmul_triton_autotune_foot_inBounds (c_ptr : RegionName)
    (M N stride_cm stride_cn BM BN GM : Nat)
    (hStrides : Valid2DStrides M N stride_cm stride_cn) :
    ∀ idx r o, own c_ptr M N stride_cm stride_cn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N stride_cm stride_cn := by
  intro idx r o ⟨hr, _, _, hm, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho, Nat.mul_comm stride_cm, Nat.mul_comm stride_cn]; exact hStrides.offset_lt hm hn⟩

/-- Full structural opaque-FP contract for `matmul_triton_autotune` directly on
`MatmulTritonAutotune.Pasted.originalKernel.toAlgKernel`. -/

theorem matmul_triton_autotune_structural (input_dtype : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM : Nat)
    (ACTIVATION : String)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK) (hGM : 0 < GM)
    (hStrides : Valid2DStrides M N stride_cm stride_cn)
    (s : BlockState) :
    GridStructural
      (originalKernel input_dtype a_ptr b_ptr c_ptr
        M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM ACTIVATION).toAlgKernel
      ⟨[cdiv M BM * cdiv N BN]⟩
      (own c_ptr M N stride_cm stride_cn BM BN GM)
      (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM)
      s ∧
    (∀ idx r o, own c_ptr M N stride_cm stride_cn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N stride_cm stride_cn) := by
  refine ⟨?_, matmul_triton_autotune_foot_inBounds c_ptr M N stride_cm stride_cn BM BN GM hStrides⟩
  have hLayout : Layout2DInjective M N stride_cm stride_cn := hStrides.toLayout
  have hNN : 0 < cdiv N BN := cdiv_pos hN hBN
  apply GridStructural.ofProgram
  · intro st idx _ _
    set st0 := st.withGridIndex idx
    set pid := idx.toPids 0
    have hpidLt : pid < cdiv M BM * cdiv N BN := grid1_pid0_lt idx
    have hst0_p0 : st0.pids 0 = pid :=
      BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_one⟩
    let nM := cdiv M BM
    let nN := cdiv N BN
    let npg := GM * nN
    let gid := pid / npg
    let fpm := gid * GM
    let gsm := min (nM - fpm) GM
    let pm := swizzleM2 nM nN GM pid
    let pn := swizzleN nM nN GM pid
    obtain ⟨hnpgPos, hfpmLt, hgsmPos, _⟩ := swizzle_group_bounds hNN hGM hpidLt
    have hpmEq : pm = fpm + (pid % npg) % gsm := rfl
    have hpnEq : pn = (pid % npg) / gsm := rfl
    let ck := originalKernel input_dtype a_ptr b_ptr c_ptr
      M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM ACTIVATION
    change ProgramStructural ck.toAlgKernel
      (own c_ptr M N stride_cm stride_cn BM BN GM idx)
      (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx) st0
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx (r, o) →
          m r o = st0.mem r o) →
        ∃ F F', exec ck.toAlgKernel st0 = some F ∧
          exec ck.toAlgKernel { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own c_ptr M N stride_cm stride_cn BM BN GM idx) st0 F ∧
          ∀ r o, own c_ptr M N stride_cm stride_cn BM BN GM idx (r, o) →
            F'.mem r o = F.mem r o := by
      intro m hAgree
      unfold exec ck originalKernel
      simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
      -- 9 scalar casts + pid
      let sc1 := st0.setReg "M" .int [] (Tile.scalar (Int.ofNat M))
      let sc2 := sc1.setReg "N" .int [] (Tile.scalar (Int.ofNat N))
      let sc3 := sc2.setReg "K" .int [] (Tile.scalar (Int.ofNat K))
      let sc4 := sc3.setReg "stride_am" .int [] (Tile.scalar (Int.ofNat stride_am))
      let sc5 := sc4.setReg "stride_ak" .int [] (Tile.scalar (Int.ofNat stride_ak))
      let sc6 := sc5.setReg "stride_bk" .int [] (Tile.scalar (Int.ofNat stride_bk))
      let sc7 := sc6.setReg "stride_bn" .int [] (Tile.scalar (Int.ofNat stride_bn))
      let sc8 := sc7.setReg "stride_cm" .int [] (Tile.scalar (Int.ofNat stride_cm))
      let sc9 := sc8.setReg "stride_cn" .int [] (Tile.scalar (Int.ofNat stride_cn))
      let s1 := sc9.setReg "pid" .int [] (Tile.scalar (Int.ofNat pid))
      let s2 := s1.setReg "num_pid_m" .int [] (Tile.scalar (Int.ofNat nM))
      let s3 := s2.setReg "num_pid_n" .int [] (Tile.scalar (Int.ofNat nN))
      let s4 := s3.setReg "num_pid_in_group" .int [] (Tile.scalar (Int.ofNat npg))
      let s5 := s4.setReg "group_id" .int [] (Tile.scalar (Int.ofNat gid))
      let s6 := s5.setReg "first_pid_m" .int [] (Tile.scalar (Int.ofNat fpm))
      let s7 := s6.setReg "group_size_m" .int [] (Tile.scalar (Int.ofNat gsm))
      let s8 := s7.setReg "pid_m" .int [] (Tile.scalar (Int.ofNat pm))
      let s9 := s8.setReg "pid_n" .int [] (Tile.scalar (Int.ofNat pn))
      let offAmV : Tile .int [BM] := Tile.vec fun i => Int.ofNat ((pm * BM + i.val) % M)
      let offBnV : Tile .int [BN] := Tile.vec fun j => Int.ofNat ((pn * BN + j.val) % N)
      let offKV : Tile .int [BK] := Tile.vec fun k => Int.ofNat k.val
      let s10 := s9.setReg "offs_am" .int [BM] offAmV
      let s11 := s10.setReg "offs_bn" .int [BN] offBnV
      let s12 := s11.setReg "offs_k" .int [BK] offKV
      let acc0V : Tile .real [BM, BN] := ⟨fun _ => (0 : WithBot ℝ)⟩
      let s13 := s12.setReg "accumulator" .real [BM, BN] acc0V
      have ⟨hC1, hC1'⟩ := stepStmt_assign_pair "M" (Op.constNat M).castNatToInt st0 m (Tile.scalar (Int.ofNat M)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC2, hC2'⟩ := stepStmt_assign_pair "N" (Op.constNat N).castNatToInt sc1 m (Tile.scalar (Int.ofNat N)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC3, hC3'⟩ := stepStmt_assign_pair "K" (Op.constNat K).castNatToInt sc2 m (Tile.scalar (Int.ofNat K)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC4, hC4'⟩ := stepStmt_assign_pair "stride_am" (Op.constNat stride_am).castNatToInt sc3 m (Tile.scalar (Int.ofNat stride_am)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC5, hC5'⟩ := stepStmt_assign_pair "stride_ak" (Op.constNat stride_ak).castNatToInt sc4 m (Tile.scalar (Int.ofNat stride_ak)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC6, hC6'⟩ := stepStmt_assign_pair "stride_bk" (Op.constNat stride_bk).castNatToInt sc5 m (Tile.scalar (Int.ofNat stride_bk)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC7, hC7'⟩ := stepStmt_assign_pair "stride_bn" (Op.constNat stride_bn).castNatToInt sc6 m (Tile.scalar (Int.ofNat stride_bn)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC8, hC8'⟩ := stepStmt_assign_pair "stride_cm" (Op.constNat stride_cm).castNatToInt sc7 m (Tile.scalar (Int.ofNat stride_cm)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC9, hC9'⟩ := stepStmt_assign_pair "stride_cn" (Op.constNat stride_cn).castNatToInt sc8 m (Tile.scalar (Int.ofNat stride_cn)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS1, hS1'⟩ := stepStmt_assign_pair "pid" (Op.programId 0).castNatToInt sc9 m
        (Tile.scalar (Int.ofNat pid))
        (by simp only [evalOp_castNatToInt_l, evalOp_programId, sc9, sc8, sc7, sc6, sc5, sc4, sc3, sc2, sc1, BlockState.setReg, hst0_p0, Option.bind_some]; rfl)
        (by simp [Op.SafeAt])
      have hNumEq : ∀ (X B : Nat), 0 < B →
          Int.ofNat X + (Int.ofNat B - 1) = Int.ofNat (X + B - 1) := by
        intro X B hB; simp only [Int.ofNat_eq_natCast]; omega
      have ⟨hS2, hS2'⟩ := stepStmt_assign_pair "num_pid_m"
        (Op.tritonDiv IntegralDType.int Broadcast.nil
          (Op.add NumericDType.int Broadcast.nil (Op.constNat M).castNatToInt
            (Op.sub NumericDType.int Broadcast.nil (Op.constNat BM).castNatToInt (Op.constInt 1)))
          (Op.constNat BM).castNatToInt)
        s1 m (Tile.scalar (Int.ofNat nM))
        (by
          show evalOp (Op.truncDiv Broadcast.nil _ _) s1 = _
          exact evalOp_truncDiv_nat_scalar _ _ s1 (M + BM - 1) BM
            (by
              simp only [evalOp_add, evalOp_sub, evalOp_castNatToInt_l, evalOp_constNat,
                evalOp_constInt_l, Option.bind_some]
              apply congrArg some; apply Tile.ext; intro u; cases u
              simp only [Tile.bop, NumericDType.add, NumericDType.sub, Tile.scalar]
              exact hNumEq M BM hBM)
            (by simp))
        (by simp [Op.SafeAt])
      have ⟨hS3, hS3'⟩ := stepStmt_assign_pair "num_pid_n"
        (Op.tritonDiv IntegralDType.int Broadcast.nil
          (Op.add NumericDType.int Broadcast.nil (Op.constNat N).castNatToInt
            (Op.sub NumericDType.int Broadcast.nil (Op.constNat BN).castNatToInt (Op.constInt 1)))
          (Op.constNat BN).castNatToInt)
        s2 m (Tile.scalar (Int.ofNat nN))
        (by
          show evalOp (Op.truncDiv Broadcast.nil _ _) s2 = _
          exact evalOp_truncDiv_nat_scalar _ _ s2 (N + BN - 1) BN
            (by
              simp only [evalOp_add, evalOp_sub, evalOp_castNatToInt_l, evalOp_constNat,
                evalOp_constInt_l, Option.bind_some]
              apply congrArg some; apply Tile.ext; intro u; cases u
              simp only [Tile.bop, NumericDType.add, NumericDType.sub, Tile.scalar]
              exact hNumEq N BN hBN)
            (by simp))
        (by simp [Op.SafeAt])
      have ⟨hS4, hS4'⟩ := stepStmt_assign_pair "num_pid_in_group"
        (Op.mul NumericDType.int Broadcast.nil (Op.constNat GM).castNatToInt (Op.ref .int [] "num_pid_n"))
        s3 m (Tile.scalar (Int.ofNat npg)) (by simp [s3, npg]; rfl) (by simp [Op.SafeAt])
      have hReqNpg : ∀ (stR : BlockState),
          stR.regs .int [] "num_pid_in_group" = some (Tile.scalar (Int.ofNat npg)) →
          evalOp ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
            (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")) stR =
            some (Tile.scalar (Int.ofNat npg)) :=
        fun stR hr => evalOp_intRequire_ne_zero _ stR npg (by simp [hr]) hnpgPos
      have ⟨hS5, hS5'⟩ := stepStmt_assign_pair "group_id"
        (Op.truncDiv Broadcast.nil (Op.ref .int [] "pid")
          ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
            (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
        s4 m (Tile.scalar (Int.ofNat gid))
        (evalOp_truncDiv_nat_scalar _ _ s4 pid npg
          (by simp [s4, s3, s2, s1]) (hReqNpg s4 (by simp [s4])))
        (by simp [Op.SafeAt])
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "first_pid_m"
        (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "group_id") (Op.constInt (Int.ofNat GM)))
        s5 m (Tile.scalar (Int.ofNat fpm)) (by simp [s5, fpm]; rfl) (by simp [Op.SafeAt])
      have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "group_size_m"
        ((Op.lt ComparableDType.int Broadcast.nil
            (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
              (Op.ref .int [] "first_pid_m"))
            (Op.constNat GM).castNatToInt).where
          (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
            (Op.ref .int [] "first_pid_m"))
          (Op.constNat GM).castNatToInt)
        s6 m (Tile.scalar (Int.ofNat gsm))
        (by
          simp only [evalOp_where_l, evalOp_lt_l, evalOp_sub, evalOp_castNatToInt_l,
            evalOp_constNat, evalOp_ref, s6, s5, s4, s3, s2, BlockState.setReg_same,
            Option.bind_some]
          apply congrArg some; apply Tile.ext; intro u; cases u
          simp only [Tile.select, Tile.cop, Tile.bop, ComparableDType.lt, NumericDType.sub,
            Tile.scalar, gsm, Nat.min_def, Int.ofNat_eq_natCast, castTile, Broadcast.leftIndex]
          have hfpmLe : fpm ≤ nM := Nat.le_of_lt hfpmLt
          by_cases hlt : nM - fpm < GM
          · have hltI : (nM : Int) - (fpm : Int) < (GM : Int) := by omega
            have hle : nM - fpm ≤ GM := Nat.le_of_lt hlt
            simp only [hltI, hle, decide_true, ite_true]
            exact (Int.ofNat_sub hfpmLe).symm
          · have hgeI : ¬ ((nM : Int) - (fpm : Int) < (GM : Int)) := by omega
            simp only [hgeI, decide_false, Bool.false_eq_true, ite_false]
            by_cases heq : nM - fpm = GM
            · rw [if_pos (le_of_eq heq), heq]
            · rw [if_neg (by omega)])
        (by simp [Op.SafeAt])
      have hReqGsm : ∀ (stR : BlockState),
          stR.regs .int [] "group_size_m" = some (Tile.scalar (Int.ofNat gsm)) →
          evalOp ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
            (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m")) stR =
            some (Tile.scalar (Int.ofNat gsm)) :=
        fun stR hr => evalOp_intRequire_ne_zero _ stR gsm (by simp [hr]) hgsmPos
      have ⟨hS8, hS8'⟩ := stepStmt_assign_pair "pid_m"
        (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "first_pid_m")
          (Op.truncMod Broadcast.nil
            (Op.truncMod Broadcast.nil (Op.ref .int [] "pid")
              ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
                (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
            ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
              (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m"))))
        s7 m (Tile.scalar (Int.ofNat pm))
        (by
          have hmod1 := evalOp_truncMod_nat_scalar (Op.ref .int [] "pid") _ s7 pid npg
            (by simp [s7, s6, s5, s4, s3, s2, s1]) (hReqNpg s7 (by simp [s7, s6, s5, s4]))
          have hmod2 := evalOp_truncMod_nat_scalar _ _ s7 (pid % npg) gsm hmod1
            (hReqGsm s7 (by simp [s7]))
          simp only [evalOp_add, evalOp_ref, s7, s6, hmod2]
          apply congrArg some; apply Tile.ext; intro u; cases u
          simp only [Tile.bop, NumericDType.add, Tile.scalar, hpmEq, Int.ofNat_eq_natCast,
            Nat.cast_add, castTile, Broadcast.leftIndex])
        (by simp [Op.SafeAt])
      have ⟨hS9, hS9'⟩ := stepStmt_assign_pair "pid_n"
        (Op.truncDiv Broadcast.nil
          (Op.truncMod Broadcast.nil (Op.ref .int [] "pid")
            ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
              (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
          ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
            (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m")))
        s8 m (Tile.scalar (Int.ofNat pn))
        (by
          have hmod1 := evalOp_truncMod_nat_scalar (Op.ref .int [] "pid") _ s8 pid npg
            (by simp [s8, s7, s6, s5, s4, s3, s2, s1]) (hReqNpg s8 (by simp [s8, s7, s6, s5, s4]))
          exact evalOp_truncDiv_nat_scalar _ _ s8 (pid % npg) gsm hmod1
            (hReqGsm s8 (by simp [s8, s7])))
        (by simp [Op.SafeAt])
      have ⟨hS10, hS10'⟩ := stepStmt_assign_pair "offs_am"
        (Op.truncMod Broadcast.scalarR
          (Op.add NumericDType.int Broadcast.scalarL
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m") (Op.constInt (Int.ofNat BM)))
            (Op.arange BM).castNatToInt)
          ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat M).castNatToInt (Op.constInt 0)).intRequire
            (Op.constNat M).castNatToInt))
        s9 m offAmV
        (by
          rw [eval_truncMod_of_eq Broadcast.scalarR _ _ s9
            ⟨fun ⟨im, _⟩ => Int.ofNat (pm * BM + im.val)⟩ (Tile.scalar (Int.ofNat M))
            (by
              simp [s9, s8]
              apply Tile.ext; intro ⟨im, u⟩; cases u
              simp only [Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar]
              norm_cast)
            (evalOp_intRequire_ne_zero _ s9 M (by simp) hM)]
          apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u
          simp only [Tile.bop, Tile.scalar, offAmV, Tile.vec]
          exact Int.ofNat_tmod _ M)
        (by simp [Op.SafeAt])
      have ⟨hS11, hS11'⟩ := stepStmt_assign_pair "offs_bn"
        (Op.truncMod Broadcast.scalarR
          (Op.add NumericDType.int Broadcast.scalarL
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n") (Op.constInt (Int.ofNat BN)))
            (Op.arange BN).castNatToInt)
          ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat N).castNatToInt (Op.constInt 0)).intRequire
            (Op.constNat N).castNatToInt))
        s10 m offBnV
        (by
          rw [eval_truncMod_of_eq Broadcast.scalarR _ _ s10
            ⟨fun ⟨jn, _⟩ => Int.ofNat (pn * BN + jn.val)⟩ (Tile.scalar (Int.ofNat N))
            (by
              simp [s10, s9]
              apply Tile.ext; intro ⟨jn, u⟩; cases u
              simp only [Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar]
              norm_cast)
            (evalOp_intRequire_ne_zero _ s10 N (by simp) hN)]
          apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u
          simp only [Tile.bop, Tile.scalar, offBnV, Tile.vec]
          exact Int.ofNat_tmod _ N)
        (by simp [Op.SafeAt])
      have ⟨hS12, hS12'⟩ := stepStmt_assign_pair "offs_k" (Op.arange BK).castNatToInt s11 m offKV
        (by simp [offKV]; apply Tile.ext; intro ⟨ik, u⟩; cases u; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS13, hS13'⟩ := stepStmt_assign_pair "accumulator" (Op.full [BM, BN] (Op.const 0))
        s12 m acc0V (by simp [acc0V]; rfl) (by simp [Op.SafeAt])
      -- Read-only K-loop (`forRangeInt`)
      let loopInv (_ : Nat) (stL : BlockState) : Prop :=
        stL.regs .int [] "pid_m" = some (Tile.scalar (Int.ofNat pm)) ∧
        stL.regs .int [] "pid_n" = some (Tile.scalar (Int.ofNat pn)) ∧
        stL.regs .int [BM] "offs_am" = some offAmV ∧
        stL.regs .int [BN] "offs_bn" = some offBnV ∧
        stL.regs .int [BK] "offs_k" = some offKV ∧
        ∃ vAcc, stL.regs .real [BM, BN] "accumulator" = some vAcc
      let loopBody : List Stmt :=
        [Stmt.assign .int [BK] "offs_kk"
          (Op.add NumericDType.int Broadcast.scalarL
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k") (Op.constNat BK).castNatToInt)
            (Op.ref .int [BK] "offs_k")),
         Stmt.assign .int [BK] "safe_k"
          ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "offs_kk")
            (Op.constNat K).castNatToInt).where
            (Op.ref .int [BK] "offs_kk") ((Op.constInt 0).broadcast [BK])),
         Stmt.assign .ptr [BM, BK] "a_ptrs"
          (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
            (Op.add NumericDType.int Broadcast.nil.consL.consR
              (Op.mul NumericDType.int Broadcast.scalarR
                (Op.expandDim (shape := [BM]) 1 (Op.ref .int [BM] "offs_am")) (Op.constNat stride_am).castNatToInt)
              (Op.mul NumericDType.int Broadcast.scalarR
                (Op.expandDim (shape := [BK]) 0 (Op.ref .int [BK] "safe_k")) (Op.constNat stride_ak).castNatToInt)).castIntToNat),
         Stmt.assign .ptr [BK, BN] "b_ptrs"
          (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
            (Op.add NumericDType.int Broadcast.nil.consL.consR
              (Op.mul NumericDType.int Broadcast.scalarR
                (Op.expandDim (shape := [BK]) 1 (Op.ref .int [BK] "safe_k")) (Op.constNat stride_bk).castNatToInt)
              (Op.mul NumericDType.int Broadcast.scalarR
                (Op.expandDim (shape := [BN]) 0 (Op.ref .int [BN] "offs_bn")) (Op.constNat stride_bn).castNatToInt)).castIntToNat),
         Stmt.assign input_dtype.toTileDType [BM, BK] "a"
          (Op.load input_dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                (Op.lt ComparableDType.int Broadcast.scalarR
                  (Op.expandDim (shape := [BK]) 0 (Op.ref .int [BK] "offs_kk")) (Op.constNat K).castNatToInt))
              ((Op.castFloat .real input_dtype (Op.const 0.0)).broadcast [BM, BK]))),
         Stmt.assign input_dtype.toTileDType [BK, BN] "b"
          (Op.load input_dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                (Op.lt ComparableDType.int Broadcast.scalarR
                  (Op.expandDim (shape := [BK]) 1 (Op.ref .int [BK] "offs_kk")) (Op.constNat K).castNatToInt))
              ((Op.castFloat .real input_dtype (Op.const 0.0)).broadcast [BK, BN]))),
         Stmt.assign .real [BM, BN] "accumulator"
          (Op.dotAcc input_dtype input_dtype .real (batch := [])
            (Op.ref input_dtype.toTileDType [BM, BK] "a")
            (Op.ref input_dtype.toTileDType [BK, BN] "b")
            (Op.ref .real [BM, BN] "accumulator"))]
      obtain ⟨sLoop, hLoop, hLoopMem, hLoopInv, hLoopM⟩ :=
        stepForRangeIntAux_readonly "k" loopBody
          (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx)
          loopInv (cdiv K BK)
          (by
            intro k stL _ ⟨hpmR, hpnR, hoffAmR, hoffBnR, hoffKR, vAcc, hAccR⟩
            let t0 := stL.setReg "k" .int [] (Tile.scalar (Int.ofNat k))
            let offKKV : Tile .int [BK] := Tile.vec fun ik => Int.ofNat (k * BK + ik.val)
            let safeKV : Tile .int [BK] := Tile.vec fun ik =>
              Int.ofNat (if k * BK + ik.val < K then k * BK + ik.val else 0)
            have ⟨hB1, hB1M⟩ := stepStmt_assign_forall "offs_kk"
              (Op.add NumericDType.int Broadcast.scalarL
                (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k") (Op.constNat BK).castNatToInt)
                (Op.ref .int [BK] "offs_k")) t0 offKKV
              (by
                simp [t0, hoffKR]
                apply Tile.ext; intro ⟨ik, u⟩; cases u
                simp only [offKKV, offKV, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, Int.ofNat_eq_natCast]
                norm_cast)
              (by simp [Op.SafeAt])
            let t1 := t0.setReg "offs_kk" .int [BK] offKKV
            have ⟨hB2, hB2M⟩ := stepStmt_assign_forall "safe_k"
              ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "offs_kk")
                (Op.constNat K).castNatToInt).where
                (Op.ref .int [BK] "offs_kk") ((Op.constInt 0).broadcast [BK])) t1 safeKV
              (by
                simp [t1]
                apply Tile.ext; intro ⟨ik, u⟩; cases u
                simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, offKKV, safeKV,
                  Tile.vec, Int.ofNat_eq_natCast, Nat.cast_lt]
                by_cases hklt : k * BK + ik.val < K <;> simp [hklt])
              (by simp [Op.SafeAt])
            let t2 := t1.setReg "safe_k" .int [BK] safeKV
            let aPV : Tile .ptr [BM, BK] := ⟨fun ⟨im, ⟨ik, _⟩⟩ =>
              (a_ptr, ((pm * BM + im.val) % M) * stride_am +
                (if k * BK + ik.val < K then k * BK + ik.val else 0) * stride_ak)⟩
            let bPV : Tile .ptr [BK, BN] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
              (b_ptr, (if k * BK + ik.val < K then k * BK + ik.val else 0) * stride_bk +
                ((pn * BN + jn.val) % N) * stride_bn)⟩
            have ⟨hB3, hB3M⟩ := stepStmt_assign_forall "a_ptrs"
              (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
                (Op.add NumericDType.int Broadcast.nil.consL.consR
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BM]) 1 (Op.ref .int [BM] "offs_am")) (Op.constNat stride_am).castNatToInt)
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 0 (Op.ref .int [BK] "safe_k")) (Op.constNat stride_ak).castNatToInt)).castIntToNat)
              t2 aPV
              (by
                simp [t2, t1, t0, hoffAmR]
                apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
                simp only [Tile.ptrAdd, Tile.scalar, NumericDType.add, NumericDType.mul,
                  offAmV, safeKV, Tile.vec, aPV, Int.ofNat_eq_natCast, Broadcast.rightIndex]
                exact Prod.ext rfl (by simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]))
              (by simp [Op.SafeAt])
            let t3 := t2.setReg "a_ptrs" .ptr [BM, BK] aPV
            have ⟨hB4, hB4M⟩ := stepStmt_assign_forall "b_ptrs"
              (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
                (Op.add NumericDType.int Broadcast.nil.consL.consR
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 1 (Op.ref .int [BK] "safe_k")) (Op.constNat stride_bk).castNatToInt)
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BN]) 0 (Op.ref .int [BN] "offs_bn")) (Op.constNat stride_bn).castNatToInt)).castIntToNat)
              t3 bPV
              (by
                simp [t3, t2, t1, t0, hoffBnR]
                apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
                simp only [Tile.ptrAdd, Tile.scalar, NumericDType.add, NumericDType.mul,
                  offBnV, safeKV, Tile.vec, bPV, Int.ofNat_eq_natCast, Broadcast.rightIndex]
                exact Prod.ext rfl (by simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]))
              (by simp [Op.SafeAt])
            let t4 := t3.setReg "b_ptrs" .ptr [BK, BN] bPV
            let mkAV : Tile .bool [BM, BK] := ⟨fun ⟨_, ⟨ik, _⟩⟩ => decide (k * BK + ik.val < K)⟩
            let mkBV : Tile .bool [BK, BN] := ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (k * BK + ik.val < K)⟩
            have hEvalMkA : evalOp
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.lt ComparableDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 0 (Op.ref .int [BK] "offs_kk")) (Op.constNat K).castNatToInt))
                t4 = some mkAV := by
              simp [t4, t3, t2, t1]
              apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
              simp only [Tile.remap, Tile.cop, ComparableDType.lt, offKKV, Tile.vec, mkAV,
                Broadcast.leftIndex, Tile.scalar, Int.ofNat_eq_natCast, Nat.cast_lt]
            obtain ⟨vA, hLoadA, hLoadAM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [BM, BK] "a_ptrs") _
              ((Op.castFloat .real input_dtype (Op.const 0.0)).broadcast [BM, BK]) .zero
              (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx)
              t4 aPV mkAV ⟨fun _ => FloatDType.cast .real input_dtype (some (0.0 : ℝ))⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (safeAt_broadcast_castFloat_const input_dtype 0.0 [BM, BK] _ t4)
              (by simp [t4, t3]) hEvalMkA
              (evalOp_broadcast_castFloat_const input_dtype 0.0 [BM, BK] t4)
              (by
                intro ⟨im, ⟨ik, u⟩⟩ hact; cases u
                simp only [mkAV, decide_eq_true_eq] at hact
                left; exact ⟨rfl, im, k * BK + ik.val, hact, by simp only [aPV, hact, ite_true]; rfl⟩)
            let t5 := t4.setReg "a" input_dtype.toTileDType [BM, BK] vA
            have hEvalMkB : evalOp
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.lt ComparableDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 1 (Op.ref .int [BK] "offs_kk")) (Op.constNat K).castNatToInt))
                t5 = some mkBV := by
              simp [t5, t4, t3, t2, t1]
              apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
              simp only [Tile.remap, Tile.cop, ComparableDType.lt, offKKV, Tile.vec, mkBV,
                Broadcast.leftIndex, Tile.scalar, Int.ofNat_eq_natCast, Nat.cast_lt]
            obtain ⟨vB, hLoadB, hLoadBM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [BK, BN] "b_ptrs") _
              ((Op.castFloat .real input_dtype (Op.const 0.0)).broadcast [BK, BN]) .zero
              (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx)
              t5 bPV mkBV ⟨fun _ => FloatDType.cast .real input_dtype (some (0.0 : ℝ))⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (safeAt_broadcast_castFloat_const input_dtype 0.0 [BK, BN] _ t5)
              (by simp [t5, t4]) hEvalMkB
              (evalOp_broadcast_castFloat_const input_dtype 0.0 [BK, BN] t5)
              (by
                intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
                simp only [mkBV, decide_eq_true_eq] at hact
                right; exact ⟨rfl, jn, k * BK + ik.val, hact, by simp only [bPV, hact, ite_true]; rfl⟩)
            let t6 := t5.setReg "b" input_dtype.toTileDType [BK, BN] vB
            let prodV := Tile.dot [] (M := BM) (K := BK) (N := BN)
              ⟨fun i => FloatDType.cast input_dtype .real (vA.data i)⟩
              ⟨fun i => FloatDType.cast input_dtype .real (vB.data i)⟩
            let vAcc' : Tile .real [BM, BN] :=
              ⟨fun i => FloatDType.cast .real .real (WithBot.realAdd (prodV.data i) (FloatDType.cast .real .real (vAcc.data i)))⟩
            let t7 := t6.setReg "accumulator" .real [BM, BN] vAcc'
            have hEvalAcc : evalOp
                (Op.dotAcc input_dtype input_dtype .real (batch := [])
                  (Op.ref input_dtype.toTileDType [BM, BK] "a")
                  (Op.ref input_dtype.toTileDType [BK, BN] "b")
                  (Op.ref .real [BM, BN] "accumulator")) t6 = some vAcc' := by
              rw [evalOp_dotAcc_l]; simp [t6, t5, t4, t3, t2, t1, t0, hAccR, vAcc', prodV]
            have hSafeAcc : Op.SafeAt (fun _ => 0) t6
                (Op.dotAcc input_dtype input_dtype .real (batch := [])
                  (Op.ref input_dtype.toTileDType [BM, BK] "a")
                  (Op.ref input_dtype.toTileDType [BK, BN] "b")
                  (Op.ref .real [BM, BN] "accumulator")) := by
              rw [safeAt_dotAcc]; simp [Op.SafeAt]
            have ⟨hB7, hB7M⟩ := stepStmt_assign_forall "accumulator" _ t6 vAcc' hEvalAcc hSafeAcc
            refine ⟨t7, ?_, rfl, ⟨?_, ?_, ?_, ?_, ?_, vAcc', ?_⟩, ?_⟩
            · have hB5 := (stepStmt_assign_eq_pair "a" _ t4 t4.mem vA hLoadA hLoadA).1
              have hB6 := (stepStmt_assign_eq_pair "b" _ t5 t5.mem vB hLoadB hLoadB).1
              exact (stepStmts.cons_some hB1).trans <| (stepStmts.cons_some hB2).trans <|
                (stepStmts.cons_some hB3).trans <| (stepStmts.cons_some hB4).trans <|
                (stepStmts.cons_some hB5).trans <| (stepStmts.cons_some hB6).trans <|
                (stepStmts.cons_some hB7).trans stepStmts.nil
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hpmR]
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hpnR]
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hoffAmR]
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hoffBnR]
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hoffKR]
            · simp [t7]
            · intro m' hAg'
              have hB5' := (stepStmt_assign_eq_pair "a" _ t4 m' vA hLoadA
                (hLoadAM m' (by simpa [t4, t3, t2, t1, t0] using hAg'))).2
              have hB6' := (stepStmt_assign_eq_pair "b" _ t5 m' vB hLoadB
                (hLoadBM m' (by simpa [t5, t4, t3, t2, t1, t0] using hAg'))).2
              change stepStmts loopBody { t0 with mem := m' } = some { t7 with mem := m' }
              exact (stepStmts.cons_some (hB1M m')).trans <| (stepStmts.cons_some (hB2M m')).trans <|
                (stepStmts.cons_some (hB3M m')).trans <| (stepStmts.cons_some (hB4M m')).trans <|
                (stepStmts.cons_some hB5').trans <| (stepStmts.cons_some hB6').trans <|
                (stepStmts.cons_some (hB7M m')).trans stepStmts.nil)
          0 s13 (Nat.zero_le _)
          ⟨by simp [s13, s12, s11, s10, s9, s8],
           by simp [s13, s12, s11, s10, s9],
           by simp [s13, s12, s11, s10],
           by simp [s13, s12, s11],
           by simp [s13, s12],
           acc0V, by simp [s13]⟩
      rcases hLoopInv with ⟨hpmL, hpnL, _, _, _, vAccL, hAccL⟩
      -- Activation ifThen
      obtain ⟨sAct, vAccA, hAct, hAct', hActMem, _, _, _, hAccA, hActRegs⟩ :=
        stepStmt_leakyRelu_pair BM BN ACTIVATION sLoop m vAccL hAccL
      have hpmA : sAct.regs .int [] "pid_m" = some (Tile.scalar (Int.ofNat pm)) := by
        rw [hActRegs .int [] "pid_m" (by decide) (by decide) (by decide), hpmL]
      have hpnA : sAct.regs .int [] "pid_n" = some (Tile.scalar (Int.ofNat pn)) := by
        rw [hActRegs .int [] "pid_n" (by decide) (by decide) (by decide), hpnL]
      -- Epilogue
      let vC : Tile .fp16 [BM, BN] := ⟨fun i => FloatDType.cast .real .fp16 (vAccA.data i)⟩
      let s14 := sAct.setReg "c" .fp16 [BM, BN] vC
      let offCmV : Tile .int [BM] := Tile.vec fun i => Int.ofNat (pm * BM + i.val)
      let offCnV : Tile .int [BN] := Tile.vec fun j => Int.ofNat (pn * BN + j.val)
      let safeCmV : Tile .int [BM] := Tile.vec fun i => Int.ofNat (if pm * BM + i.val < M then pm * BM + i.val else 0)
      let safeCnV : Tile .int [BN] := Tile.vec fun j => Int.ofNat (if pn * BN + j.val < N then pn * BN + j.val else 0)
      let s15 := s14.setReg "offs_cm" .int [BM] offCmV
      let s16 := s15.setReg "offs_cn" .int [BN] offCnV
      let s17 := s16.setReg "safe_cm" .int [BM] safeCmV
      let s18 := s17.setReg "safe_cn" .int [BN] safeCnV
      let cPtrsV : Tile .ptr [BM, BN] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        (c_ptr, stride_cm * (if pm * BM + im.val < M then pm * BM + im.val else 0) +
                stride_cn * (if pn * BN + jn.val < N then pn * BN + jn.val else 0))⟩
      let s19 := s18.setReg "c_ptrs" .ptr [BM, BN] cPtrsV
      let cMaskV : Tile .bool [BM, BN] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        decide (pm * BM + im.val < M) && decide (pn * BN + jn.val < N)⟩
      let s20 := s19.setReg "c_mask" .bool [BM, BN] cMaskV
      have ⟨hS14, hS14'⟩ := stepStmt_assign_pair "c"
        (Op.castFloat .real .fp16 (Op.withPrecision .real .fp32 (Op.ref .real [BM, BN] "accumulator")))
        sAct m vC
        (by rw [evalOp_castFloat, evalOp_withPrecision_l]; simp [hAccA, vC])
        (by rw [safeAt_castFloat, safeAt_withPrecision]; simp [Op.SafeAt])
      have ⟨hS15, hS15'⟩ := stepStmt_assign_pair "offs_cm"
        (Op.add NumericDType.int Broadcast.scalarL
          (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m") (Op.constInt (Int.ofNat BM)))
          (Op.arange BM).castNatToInt) s14 m offCmV
        (by
          simp [s14, hpmA]
          apply Tile.ext; intro ⟨im, u⟩; cases u
          simp only [offCmV, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, Int.ofNat_eq_natCast]
          norm_cast)
        (by simp [Op.SafeAt])
      have ⟨hS16, hS16'⟩ := stepStmt_assign_pair "offs_cn"
        (Op.add NumericDType.int Broadcast.scalarL
          (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n") (Op.constInt (Int.ofNat BN)))
          (Op.arange BN).castNatToInt) s15 m offCnV
        (by
          simp [s15, s14, hpnA]
          apply Tile.ext; intro ⟨jn, u⟩; cases u
          simp only [offCnV, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, Int.ofNat_eq_natCast]
          norm_cast)
        (by simp [Op.SafeAt])
      have ⟨hS17, hS17'⟩ := stepStmt_assign_pair "safe_cm"
        ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BM] "offs_cm")
          (Op.constNat M).castNatToInt).where (Op.ref .int [BM] "offs_cm") ((Op.constInt 0).broadcast [BM]))
        s16 m safeCmV
        (by
          simp [s16, s15]
          apply Tile.ext; intro ⟨im, u⟩; cases u
          simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, offCmV, safeCmV,
            Tile.vec, Int.ofNat_eq_natCast, Nat.cast_lt]
          by_cases hmlt : pm * BM + im.val < M <;> simp [hmlt])
        (by simp [Op.SafeAt])
      have ⟨hS18, hS18'⟩ := stepStmt_assign_pair "safe_cn"
        ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BN] "offs_cn")
          (Op.constNat N).castNatToInt).where (Op.ref .int [BN] "offs_cn") ((Op.constInt 0).broadcast [BN]))
        s17 m safeCnV
        (by
          simp [s17, s16]
          apply Tile.ext; intro ⟨jn, u⟩; cases u
          simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, offCnV, safeCnV,
            Tile.vec, Int.ofNat_eq_natCast, Nat.cast_lt]
          by_cases hnlt : pn * BN + jn.val < N <;> simp [hnlt])
        (by simp [Op.SafeAt])
      have ⟨hS19, hS19'⟩ := stepStmt_assign_pair "c_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr)
          (Op.add NumericDType.int Broadcast.nil.consL.consR
            (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat stride_cm).castNatToInt
              (Op.expandDim (shape := [BM]) 1 (Op.ref .int [BM] "safe_cm")))
            (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat stride_cn).castNatToInt
              (Op.expandDim (shape := [BN]) 0 (Op.ref .int [BN] "safe_cn")))).castIntToNat)
        s18 m cPtrsV
        (by
          simp [s18, s17]
          apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.scalar, NumericDType.add, NumericDType.mul,
            safeCmV, safeCnV, Tile.vec, cPtrsV, Int.ofNat_eq_natCast, Broadcast.rightIndex]
          exact Prod.ext rfl (by simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]))
        (by simp [Op.SafeAt])
      have ⟨hS20, hS20'⟩ := stepStmt_assign_pair "c_mask"
        (Op.boolAnd Broadcast.nil.consL.consR
          (Op.lt ComparableDType.int Broadcast.scalarR
            (Op.expandDim (shape := [BM]) 1 (Op.ref .int [BM] "offs_cm")) (Op.constNat M).castNatToInt)
          (Op.lt ComparableDType.int Broadcast.scalarR
            (Op.expandDim (shape := [BN]) 0 (Op.ref .int [BN] "offs_cn")) (Op.constNat N).castNatToInt))
        s19 m cMaskV
        (by
          simp [s19, s18, s17, s16, s15]
          apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp only [cMaskV, offCmV, offCnV, Tile.vec, Tile.bop, Tile.cop, ComparableDType.lt,
            Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, Nat.cast_lt])
        (by simp [Op.SafeAt])
      obtain ⟨F, F', hStore, hStore', hW, _, _, _, _, _, _, _, _, _, hEq⟩ :=
        stepStmt_store_ptr_mask_structural
          (Op.ref .ptr [BM, BN] "c_ptrs") (Op.ref .fp16 [BM, BN] "c") (Op.ref .bool [BM, BN] "c_mask")
          (own c_ptr M N stride_cm stride_cn BM BN GM idx)
          s20 m cPtrsV vC cMaskV
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          (by simp [s20, s19]) (by simp [s20, s19, s18, s17, s16, s15, s14]) (by simp [s20])
          (by
            intro ⟨im, ⟨jn, u⟩⟩ hact; cases u
            simp only [cMaskV, Bool.and_eq_true, decide_eq_true_eq] at hact
            exact ⟨rfl, im, jn, hact.1, hact.2, by simp only [cPtrsV, hact.1, hact.2, ite_true]; rfl⟩)
          (by
            intro r o ⟨hr, im, jn, hm, hn, ho⟩
            change pm * BM + im.val < M at hm
            change pn * BN + jn.val < N at hn
            change o = stride_cm * (pm * BM + im.val) + stride_cn * (pn * BN + jn.val) at ho
            refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, ?_, ?_⟩
            · simp only [cMaskV, hm, hn, decide_true, Bool.and_self]
            · exact Prod.ext hr.symm (by simp only [cPtrsV, hm, hn, ite_true]; exact ho.symm))
      have hKStop : ∀ (stK : BlockState),
          evalOp (Op.tritonDiv IntegralDType.int Broadcast.nil
            (Op.add NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
              (Op.sub NumericDType.int Broadcast.nil (Op.constNat BK).castNatToInt (Op.constInt 1)))
            (Op.constNat BK).castNatToInt) stK = some (Tile.scalar (Int.ofNat (cdiv K BK))) := by
        intro stK
        show evalOp (Op.truncDiv Broadcast.nil _ _) stK = _
        exact evalOp_truncDiv_nat_scalar _ _ stK (K + BK - 1) BK
          (by
            simp only [evalOp_add, evalOp_sub, evalOp_castNatToInt_l, evalOp_constNat,
              evalOp_constInt_l, Option.bind_some]
            apply congrArg some; apply Tile.ext; intro u; cases u
            simp only [Tile.bop, NumericDType.add, NumericDType.sub, Tile.scalar]
            exact hNumEq K BK hBK)
          (by simp)
      have hLoopStep : stepStmt (Stmt.forRangeInt "k" (Op.constInt (Int.ofNat 0))
          (Op.tritonDiv IntegralDType.int Broadcast.nil
            (Op.add NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
              (Op.sub NumericDType.int Broadcast.nil (Op.constNat BK).castNatToInt (Op.constInt 1)))
            (Op.constNat BK).castNatToInt)
          (Op.constNat 1) loopBody) s13 = some sLoop := by
        rw [stepStmt]; simp only [evalOp_constInt_l, hKStop, evalOp_constNat]
        exact hLoop
      have hLoopStep' : stepStmt (Stmt.forRangeInt "k" (Op.constInt (Int.ofNat 0))
          (Op.tritonDiv IntegralDType.int Broadcast.nil
            (Op.add NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
              (Op.sub NumericDType.int Broadcast.nil (Op.constNat BK).castNatToInt (Op.constInt 1)))
            (Op.constNat BK).castNatToInt)
          (Op.constNat 1) loopBody) { s13 with mem := m } = some { sLoop with mem := m } := by
        rw [stepStmt]; simp only [evalOp_constInt_l, hKStop, evalOp_constNat]
        exact hLoopM m (by simpa [s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
          sc9, sc8, sc7, sc6, sc5, sc4, sc3, sc2, sc1] using hAgree)
      refine ⟨F, F', ?_, ?_, ?_, hEq⟩
      · rw [stepStmts.cons_some hC1, stepStmts.cons_some hC2, stepStmts.cons_some hC3,
            stepStmts.cons_some hC4, stepStmts.cons_some hC5, stepStmts.cons_some hC6,
            stepStmts.cons_some hC7, stepStmts.cons_some hC8, stepStmts.cons_some hC9,
            stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
            stepStmts.cons_some hS4, stepStmts.cons_some hS5, stepStmts.cons_some hS6,
            stepStmts.cons_some hS7, stepStmts.cons_some hS8, stepStmts.cons_some hS9,
            stepStmts.cons_some hS10, stepStmts.cons_some hS11, stepStmts.cons_some hS12,
            stepStmts.cons_some hS13]
        erw [stepStmts.cons_some hLoopStep]
        rw [stepStmts.cons_some hAct]
        erw [stepStmts.cons_some hS14, stepStmts.cons_some hS15, stepStmts.cons_some hS16,
            stepStmts.cons_some hS17, stepStmts.cons_some hS18, stepStmts.cons_some hS19,
            stepStmts.cons_some hS20, stepStmts.cons_some hStore]
        exact stepStmts.nil
      · rw [stepStmts.cons_some hC1', stepStmts.cons_some hC2', stepStmts.cons_some hC3',
            stepStmts.cons_some hC4', stepStmts.cons_some hC5', stepStmts.cons_some hC6',
            stepStmts.cons_some hC7', stepStmts.cons_some hC8', stepStmts.cons_some hC9',
            stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
            stepStmts.cons_some hS4', stepStmts.cons_some hS5', stepStmts.cons_some hS6',
            stepStmts.cons_some hS7', stepStmts.cons_some hS8', stepStmts.cons_some hS9',
            stepStmts.cons_some hS10', stepStmts.cons_some hS11', stepStmts.cons_some hS12',
            stepStmts.cons_some hS13']
        erw [stepStmts.cons_some hLoopStep']
        rw [stepStmts.cons_some hAct']
        erw [stepStmts.cons_some hS14', stepStmts.cons_some hS15', stepStmts.cons_some hS16',
            stepStmts.cons_some hS17', stepStmts.cons_some hS18', stepStmts.cons_some hS19',
            stepStmts.cons_some hS20', stepStmts.cons_some hStore']
        exact stepStmts.nil
      · intro r o hnot
        have h1 := hW r o hnot
        have h2 : s20.mem r o = st0.mem r o := by
          simp only [s20, s19, s18, s17, s16, s15, s14, BlockState.setReg, hActMem, hLoopMem,
            s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
            sc9, sc8, sc7, sc6, sc5, sc4, sc3, sc2, sc1]
        exact h2.symm.trans h1
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne ⟨r, o⟩
      ⟨_, im₁, jn₁, hm₁, hn₁, ho₁⟩ ⟨_, im₂, jn₂, hm₂, hn₂, ho₂⟩
    dsimp only at ho₁ ho₂ hm₁ hn₁ hm₂ hn₂
    have ho₁' : o = (swizzleM2 (cdiv M BM) (cdiv N BN) GM (idx₁.toPids 0) * BM + im₁.val) * stride_cm +
        (swizzleN (cdiv M BM) (cdiv N BN) GM (idx₁.toPids 0) * BN + jn₁.val) * stride_cn := by
      rw [ho₁]; ring
    have ho₂' : o = (swizzleM2 (cdiv M BM) (cdiv N BN) GM (idx₂.toPids 0) * BM + im₂.val) * stride_cm +
        (swizzleN (cdiv M BM) (cdiv N BN) GM (idx₂.toPids 0) * BN + jn₂.val) * stride_cn := by
      rw [ho₂]; ring
    have hrc := hLayout _ _ _ _ hm₁ hn₁ hm₂ hn₂ (ho₁'.symm.trans ho₂')
    have hpm := (block_coord_inj im₁.isLt im₂.isLt hrc.1).1
    have hpn := (block_coord_inj jn₁.isLt jn₂.isLt hrc.2).1
    have hpid := swizzle2_inj hNN hGM (grid1_pid0_lt idx₁) (grid1_pid0_lt idx₂) hpm hpn
    exact hne (grid1_ext hpid)

end Row4MatmulTritonAutotune

/-! ## Section 5: Row 8 — `matmul_leakyrelu_fp8` -/

namespace Row8MatmulLeakyreluFp8

open VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.Pasted

/-- Per-program owned output footprint for `matmul_leakyrelu_fp8` (using `active_group_m = min GM (cdiv M BM)`). -/
def own (c_ptr : RegionName) (M N stride_cm stride_cn BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN]⟩) : WriteFootprint :=
  Row7MatmulLeakyrelu.own c_ptr M N stride_cm stride_cn BM BN (min GM (cdiv M BM)) idx

/-- Tight per-program read domain for `matmul_leakyrelu_fp8`. -/
def readDom (a_ptr b_ptr : RegionName) (M N K stride_am stride_ak stride_bk stride_bn BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN]⟩) : WriteFootprint :=
  Row7MatmulLeakyrelu.readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN (min GM (cdiv M BM)) idx

/-- `matmul_leakyrelu_fp8`'s quoted `originalKernel` projects cleanly through `toAlgorithm?`. -/
theorem matmul_leakyrelu_fp8_toAlgorithm_ok (a_ptr b_ptr c_ptr : RegionName)
    (M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM : Nat)
    (ACTIVATION : String) :
    let ck := originalKernel a_ptr b_ptr c_ptr
      M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM ACTIVATION
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  simp [originalKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]

/-- In-bounds write footprint for `matmul_leakyrelu_fp8`: every active write targets `c_ptr`
strictly below `stride2DExtent M N stride_cm stride_cn`. -/
theorem matmul_leakyrelu_fp8_foot_inBounds (c_ptr : RegionName)
    (M N stride_cm stride_cn BM BN GM : Nat)
    (hStrides : Valid2DStrides M N stride_cm stride_cn) :
    ∀ idx r o, own c_ptr M N stride_cm stride_cn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N stride_cm stride_cn := by
  intro idx r o ⟨hr, _, _, hm, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho, Nat.mul_comm stride_cm, Nat.mul_comm stride_cn]; exact hStrides.offset_lt hm hn⟩

/-- Full structural opaque-FP contract for `matmul_leakyrelu_fp8` directly on
`MatmulLeakyreluFp8ScalarCast.Pasted.originalKernel.toAlgKernel`. -/

theorem matmul_leakyrelu_fp8_structural (a_ptr b_ptr c_ptr : RegionName)
    (M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM : Nat)
    (ACTIVATION : String)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK) (hGM : 0 < GM)
    (hStrides : Valid2DStrides M N stride_cm stride_cn)
    (s : BlockState) :
    GridStructural
      (originalKernel a_ptr b_ptr c_ptr
        M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM ACTIVATION).toAlgKernel
      ⟨[cdiv M BM * cdiv N BN]⟩
      (own c_ptr M N stride_cm stride_cn BM BN GM)
      (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM)
      s ∧
    (∀ idx r o, own c_ptr M N stride_cm stride_cn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N stride_cm stride_cn) := by
  refine ⟨?_, matmul_leakyrelu_fp8_foot_inBounds c_ptr M N stride_cm stride_cn BM BN GM hStrides⟩
  have hLayout : Layout2DInjective M N stride_cm stride_cn := hStrides.toLayout
  have hNM : 0 < cdiv M BM := cdiv_pos hM hBM
  have hNN : 0 < cdiv N BN := cdiv_pos hN hBN
  set agm := min GM (cdiv M BM)
  have hAgmPos : 0 < agm := Nat.lt_min.mpr ⟨hGM, hNM⟩
  have hCdivEval : ∀ (X B : Nat) (stE : BlockState), 0 < B →
      evalOp (Op.add NumericDType.int Broadcast.nil
        (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat X).castNatToInt (Op.constNat B).castNatToInt)
        (Op.ne ComparableDType.int Broadcast.nil
          (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat X).castNatToInt (Op.constNat B).castNatToInt)
          (Op.constInt 0)).boolToInt) stE = some (Tile.scalar (Int.ofNat (cdiv X B))) := by
    intro X B stE hB
    have hd : evalOp (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat X).castNatToInt (Op.constNat B).castNatToInt) stE =
        some (Tile.scalar (Int.ofNat (X / B))) :=
      evalOp_truncDiv_nat_scalar _ _ stE X B (by simp) (by simp)
    have hm : evalOp (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat X).castNatToInt (Op.constNat B).castNatToInt) stE =
        some (Tile.scalar (Int.ofNat (X % B))) :=
      evalOp_truncMod_nat_scalar _ _ stE X B (by simp) (by simp)
    have hb : evalOp (Op.ne ComparableDType.int Broadcast.nil
        (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat X).castNatToInt (Op.constNat B).castNatToInt)
        (Op.constInt 0)).boolToInt stE =
        some ⟨fun _ => if decide (Int.ofNat (X % B) ≠ 0) then (1 : Int) else 0⟩ :=
      evalOp_boolToInt _ stE (Tile.scalar (decide (Int.ofNat (X % B) ≠ 0))) (by
        rw [evalOp_ne_l, hm]; simp only [evalOp_constInt_l]; rfl)
    simp only [evalOp_add, hd, hb]
    apply congrArg some; apply Tile.ext; intro u; cases u
    simp only [Tile.bop, NumericDType.add, Tile.scalar, cdiv_eq_div_add_rem hB]
    by_cases h0 : X % B = 0
    · simp [h0]
    · have hne : Int.ofNat (X % B) ≠ 0 := Int.ofNat_ne_zero.mpr h0
      rw [if_pos h0, decide_eq_true hne, if_pos rfl]
      simp only [Int.ofNat_eq_natCast, Nat.cast_add, Nat.cast_one]
  apply GridStructural.ofProgram
  · intro st idx _ _
    set st0 := st.withGridIndex idx
    set pid := idx.toPids 0
    have hpidLt : pid < cdiv M BM * cdiv N BN := grid1_pid0_lt idx
    have hst0_p0 : st0.pids 0 = pid :=
      BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_one⟩
    let nM := cdiv M BM
    let nN := cdiv N BN
    let npg := agm * nN
    let gid := pid / npg
    let fpm := gid * agm
    let gsm := min (nM - fpm) agm
    let pm := swizzleM2 nM nN agm pid
    let pn := swizzleN nM nN agm pid
    obtain ⟨hnpgPos, hfpmLt, hgsmPos, _⟩ := swizzle_group_bounds hNN hAgmPos hpidLt
    have hpmEq : pm = fpm + (pid % npg) % gsm := rfl
    have hpnEq : pn = (pid % npg) / gsm := rfl
    let ck := originalKernel a_ptr b_ptr c_ptr
      M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BM BN BK GM ACTIVATION
    change ProgramStructural ck.toAlgKernel
      (own c_ptr M N stride_cm stride_cn BM BN GM idx)
      (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx) st0
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx (r, o) →
          m r o = st0.mem r o) →
        ∃ F F', exec ck.toAlgKernel st0 = some F ∧
          exec ck.toAlgKernel { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own c_ptr M N stride_cm stride_cn BM BN GM idx) st0 F ∧
          ∀ r o, own c_ptr M N stride_cm stride_cn BM BN GM idx (r, o) →
            F'.mem r o = F.mem r o := by
      intro m hAgree
      unfold exec ck originalKernel
      simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
      let sc1 := st0.setReg "M" .int [] (Tile.scalar (Int.ofNat M))
      let sc2 := sc1.setReg "N" .int [] (Tile.scalar (Int.ofNat N))
      let sc3 := sc2.setReg "K" .int [] (Tile.scalar (Int.ofNat K))
      let sc4 := sc3.setReg "stride_am" .int [] (Tile.scalar (Int.ofNat stride_am))
      let sc5 := sc4.setReg "stride_ak" .int [] (Tile.scalar (Int.ofNat stride_ak))
      let sc6 := sc5.setReg "stride_bk" .int [] (Tile.scalar (Int.ofNat stride_bk))
      let sc7 := sc6.setReg "stride_bn" .int [] (Tile.scalar (Int.ofNat stride_bn))
      let sc8 := sc7.setReg "stride_cm" .int [] (Tile.scalar (Int.ofNat stride_cm))
      let sc9 := sc8.setReg "stride_cn" .int [] (Tile.scalar (Int.ofNat stride_cn))
      let s1 := sc9.setReg "pid" .int [] (Tile.scalar (Int.ofNat pid))
      let s2 := s1.setReg "num_pid_m" .int [] (Tile.scalar (Int.ofNat nM))
      let s3 := s2.setReg "num_pid_n" .int [] (Tile.scalar (Int.ofNat nN))
      let s3a := s3.setReg "active_group_m" .int [] (Tile.scalar (Int.ofNat agm))
      let s4 := s3a.setReg "num_pid_in_group" .int [] (Tile.scalar (Int.ofNat npg))
      let s5 := s4.setReg "group_id" .int [] (Tile.scalar (Int.ofNat gid))
      let s6 := s5.setReg "first_pid_m" .int [] (Tile.scalar (Int.ofNat fpm))
      let s7 := s6.setReg "group_size_m" .int [] (Tile.scalar (Int.ofNat gsm))
      let s8 := s7.setReg "pid_m" .int [] (Tile.scalar (Int.ofNat pm))
      let s9 := s8.setReg "pid_n" .int [] (Tile.scalar (Int.ofNat pn))
      let offAmV : Tile .int [BM] := Tile.vec fun i => Int.ofNat ((pm * BM + i.val) % M)
      let offBnV : Tile .int [BN] := Tile.vec fun j => Int.ofNat ((pn * BN + j.val) % N)
      let lanesKV : Tile .int [BK] := Tile.vec fun k => Int.ofNat k.val
      let s10 := s9.setReg "offs_am" .int [BM] offAmV
      let s11 := s10.setReg "offs_bn" .int [BN] offBnV
      let s12 := s11.setReg "lanes_k" .int [BK] lanesKV
      let acc0V : Tile .real [BM, BN] := ⟨fun _ => (0 : WithBot ℝ)⟩
      let s13 := s12.setReg "accumulator" .real [BM, BN] acc0V
      let s13k := s13.setReg "k_tiles" .int [] (Tile.scalar (Int.ofNat (cdiv K BK)))
      have ⟨hC1, hC1'⟩ := stepStmt_assign_pair "M" (Op.constNat M).castNatToInt st0 m (Tile.scalar (Int.ofNat M)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC2, hC2'⟩ := stepStmt_assign_pair "N" (Op.constNat N).castNatToInt sc1 m (Tile.scalar (Int.ofNat N)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC3, hC3'⟩ := stepStmt_assign_pair "K" (Op.constNat K).castNatToInt sc2 m (Tile.scalar (Int.ofNat K)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC4, hC4'⟩ := stepStmt_assign_pair "stride_am" (Op.constNat stride_am).castNatToInt sc3 m (Tile.scalar (Int.ofNat stride_am)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC5, hC5'⟩ := stepStmt_assign_pair "stride_ak" (Op.constNat stride_ak).castNatToInt sc4 m (Tile.scalar (Int.ofNat stride_ak)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC6, hC6'⟩ := stepStmt_assign_pair "stride_bk" (Op.constNat stride_bk).castNatToInt sc5 m (Tile.scalar (Int.ofNat stride_bk)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC7, hC7'⟩ := stepStmt_assign_pair "stride_bn" (Op.constNat stride_bn).castNatToInt sc6 m (Tile.scalar (Int.ofNat stride_bn)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC8, hC8'⟩ := stepStmt_assign_pair "stride_cm" (Op.constNat stride_cm).castNatToInt sc7 m (Tile.scalar (Int.ofNat stride_cm)) (by simp) (by simp [Op.SafeAt])
      have ⟨hC9, hC9'⟩ := stepStmt_assign_pair "stride_cn" (Op.constNat stride_cn).castNatToInt sc8 m (Tile.scalar (Int.ofNat stride_cn)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS1, hS1'⟩ := stepStmt_assign_pair "pid" (Op.programId 0).castNatToInt sc9 m
        (Tile.scalar (Int.ofNat pid))
        (by simp only [evalOp_castNatToInt_l, evalOp_programId, sc9, sc8, sc7, sc6, sc5, sc4, sc3, sc2, sc1, BlockState.setReg, hst0_p0, Option.bind_some]; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS2, hS2'⟩ := stepStmt_assign_pair "num_pid_m"
        (Op.add NumericDType.int Broadcast.nil
          (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat M).castNatToInt (Op.constNat BM).castNatToInt)
          (Op.ne ComparableDType.int Broadcast.nil
            (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat M).castNatToInt (Op.constNat BM).castNatToInt)
            (Op.constInt 0)).boolToInt) s1 m (Tile.scalar (Int.ofNat nM))
        (hCdivEval M BM s1 hBM) (by simp [Op.SafeAt])
      have ⟨hS3, hS3'⟩ := stepStmt_assign_pair "num_pid_n"
        (Op.add NumericDType.int Broadcast.nil
          (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat N).castNatToInt (Op.constNat BN).castNatToInt)
          (Op.ne ComparableDType.int Broadcast.nil
            (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat N).castNatToInt (Op.constNat BN).castNatToInt)
            (Op.constInt 0)).boolToInt) s2 m (Tile.scalar (Int.ofNat nN))
        (hCdivEval N BN s2 hBN) (by simp [Op.SafeAt])
      have ⟨hS3a, hS3a'⟩ := stepStmt_assign_pair "active_group_m"
        ((Op.lt ComparableDType.int Broadcast.nil (Op.constNat GM).castNatToInt (Op.ref .int [] "num_pid_m")).where
          (Op.constNat GM).castNatToInt (Op.ref .int [] "num_pid_m"))
        s3 m (Tile.scalar (Int.ofNat agm))
        (by
          simp only [evalOp_where_l, evalOp_lt_l, evalOp_castNatToInt_l, evalOp_constNat,
            evalOp_ref, s3, s2, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro u; cases u
          simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, agm, nM, Nat.min_def,
            Int.ofNat_eq_natCast, castTile, Broadcast.leftIndex, Broadcast.rightIndex]
          by_cases hlt : GM < cdiv M BM
          · have hltI : (GM : Int) < (cdiv M BM : Int) := by omega
            have hle : GM ≤ cdiv M BM := Nat.le_of_lt hlt
            simp only [hltI, hle, decide_true, ite_true]
          · have hgeI : ¬ ((GM : Int) < (cdiv M BM : Int)) := by omega
            simp only [hgeI, decide_false, Bool.false_eq_true, ite_false]
            by_cases heq : GM = cdiv M BM
            · rw [if_pos (le_of_eq heq), heq]
            · rw [if_neg (by omega)])
        (by simp [Op.SafeAt])
      have ⟨hS4, hS4'⟩ := stepStmt_assign_pair "num_pid_in_group"
        (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "active_group_m") (Op.ref .int [] "num_pid_n"))
        s3a m (Tile.scalar (Int.ofNat npg)) (by simp [s3a, s3, npg]; rfl) (by simp [Op.SafeAt])
      have hReqNpg : ∀ (stR : BlockState),
          stR.regs .int [] "num_pid_in_group" = some (Tile.scalar (Int.ofNat npg)) →
          evalOp ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
            (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")) stR =
            some (Tile.scalar (Int.ofNat npg)) :=
        fun stR hr => evalOp_intRequire_ne_zero _ stR npg (by simp [hr]) hnpgPos
      have ⟨hS5, hS5'⟩ := stepStmt_assign_pair "group_id"
        (Op.truncDiv Broadcast.nil (Op.ref .int [] "pid")
          ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
            (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
        s4 m (Tile.scalar (Int.ofNat gid))
        (evalOp_truncDiv_nat_scalar _ _ s4 pid npg
          (by simp [s4, s3a, s3, s2, s1]) (hReqNpg s4 (by simp [s4])))
        (by simp [Op.SafeAt])
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "first_pid_m"
        (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "group_id") (Op.ref .int [] "active_group_m"))
        s5 m (Tile.scalar (Int.ofNat fpm)) (by simp [s5, s4, s3a, fpm]; rfl) (by simp [Op.SafeAt])
      have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "group_size_m"
        ((Op.lt ComparableDType.int Broadcast.nil
            (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
              (Op.ref .int [] "first_pid_m"))
            (Op.ref .int [] "active_group_m")).where
          (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
            (Op.ref .int [] "first_pid_m"))
          (Op.ref .int [] "active_group_m"))
        s6 m (Tile.scalar (Int.ofNat gsm))
        (by
          simp only [evalOp_where_l, evalOp_lt_l, evalOp_sub, evalOp_ref,
            s6, s5, s4, s3a, s3, s2, BlockState.setReg_same]
          apply congrArg some; apply Tile.ext; intro u; cases u
          simp only [Tile.select, Tile.cop, Tile.bop, ComparableDType.lt, NumericDType.sub,
            Tile.scalar, gsm, Nat.min_def, Int.ofNat_eq_natCast, castTile, Broadcast.leftIndex]
          have hfpmLe : fpm ≤ nM := Nat.le_of_lt hfpmLt
          by_cases hlt : nM - fpm < agm
          · have hltI : (nM : Int) - (fpm : Int) < (agm : Int) := by omega
            have hle : nM - fpm ≤ agm := Nat.le_of_lt hlt
            simp only [hltI, hle, decide_true, ite_true]
            exact (Int.ofNat_sub hfpmLe).symm
          · have hgeI : ¬ ((nM : Int) - (fpm : Int) < (agm : Int)) := by omega
            simp only [hgeI, decide_false, Bool.false_eq_true, ite_false]
            by_cases heq : nM - fpm = agm
            · rw [if_pos (le_of_eq heq), heq]
            · rw [if_neg (by omega)])
        (by simp [Op.SafeAt])
      have hReqGsm : ∀ (stR : BlockState),
          stR.regs .int [] "group_size_m" = some (Tile.scalar (Int.ofNat gsm)) →
          evalOp ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
            (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m")) stR =
            some (Tile.scalar (Int.ofNat gsm)) :=
        fun stR hr => evalOp_intRequire_ne_zero _ stR gsm (by simp [hr]) hgsmPos
      have ⟨hS8, hS8'⟩ := stepStmt_assign_pair "pid_m"
        (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "first_pid_m")
          (Op.truncMod Broadcast.nil
            (Op.truncMod Broadcast.nil (Op.ref .int [] "pid")
              ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
                (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
            ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
              (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m"))))
        s7 m (Tile.scalar (Int.ofNat pm))
        (by
          have hmod1 := evalOp_truncMod_nat_scalar (Op.ref .int [] "pid") _ s7 pid npg
            (by simp [s7, s6, s5, s4, s3a, s3, s2, s1]) (hReqNpg s7 (by simp [s7, s6, s5, s4]))
          have hmod2 := evalOp_truncMod_nat_scalar _ _ s7 (pid % npg) gsm hmod1
            (hReqGsm s7 (by simp [s7]))
          simp only [evalOp_add, evalOp_ref, s7, s6, hmod2]
          apply congrArg some; apply Tile.ext; intro u; cases u
          simp only [Tile.bop, NumericDType.add, Tile.scalar, hpmEq, Int.ofNat_eq_natCast,
            Nat.cast_add, castTile, Broadcast.leftIndex])
        (by simp [Op.SafeAt])
      have ⟨hS9, hS9'⟩ := stepStmt_assign_pair "pid_n"
        (Op.truncDiv Broadcast.nil
          (Op.truncMod Broadcast.nil (Op.ref .int [] "pid")
            ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
              (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
          ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
            (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m")))
        s8 m (Tile.scalar (Int.ofNat pn))
        (by
          have hmod1 := evalOp_truncMod_nat_scalar (Op.ref .int [] "pid") _ s8 pid npg
            (by simp [s8, s7, s6, s5, s4, s3a, s3, s2, s1]) (hReqNpg s8 (by simp [s8, s7, s6, s5, s4]))
          exact evalOp_truncDiv_nat_scalar _ _ s8 (pid % npg) gsm hmod1
            (hReqGsm s8 (by simp [s8, s7])))
        (by simp [Op.SafeAt])
      have ⟨hS10, hS10'⟩ := stepStmt_assign_pair "offs_am"
        (Op.truncMod Broadcast.scalarR
          (Op.add NumericDType.int Broadcast.scalarL
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m") (Op.constInt (Int.ofNat BM)))
            (Op.arange BM).castNatToInt)
          ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat M).castNatToInt (Op.constInt 0)).intRequire
            (Op.constNat M).castNatToInt))
        s9 m offAmV
        (by
          rw [eval_truncMod_of_eq Broadcast.scalarR _ _ s9
            ⟨fun ⟨im, _⟩ => Int.ofNat (pm * BM + im.val)⟩ (Tile.scalar (Int.ofNat M))
            (by
              simp [s9, s8]
              apply Tile.ext; intro ⟨im, u⟩; cases u
              simp only [Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar]
              norm_cast)
            (evalOp_intRequire_ne_zero _ s9 M (by simp) hM)]
          apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u
          simp only [Tile.bop, Tile.scalar, offAmV, Tile.vec]
          exact Int.ofNat_tmod _ M)
        (by simp [Op.SafeAt])
      have ⟨hS11, hS11'⟩ := stepStmt_assign_pair "offs_bn"
        (Op.truncMod Broadcast.scalarR
          (Op.add NumericDType.int Broadcast.scalarL
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n") (Op.constInt (Int.ofNat BN)))
            (Op.arange BN).castNatToInt)
          ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat N).castNatToInt (Op.constInt 0)).intRequire
            (Op.constNat N).castNatToInt))
        s10 m offBnV
        (by
          rw [eval_truncMod_of_eq Broadcast.scalarR _ _ s10
            ⟨fun ⟨jn, _⟩ => Int.ofNat (pn * BN + jn.val)⟩ (Tile.scalar (Int.ofNat N))
            (by
              simp [s10, s9]
              apply Tile.ext; intro ⟨jn, u⟩; cases u
              simp only [Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar]
              norm_cast)
            (evalOp_intRequire_ne_zero _ s10 N (by simp) hN)]
          apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u
          simp only [Tile.bop, Tile.scalar, offBnV, Tile.vec]
          exact Int.ofNat_tmod _ N)
        (by simp [Op.SafeAt])
      have ⟨hS12, hS12'⟩ := stepStmt_assign_pair "lanes_k" (Op.arange BK).castNatToInt s11 m lanesKV
        (by simp [lanesKV]; apply Tile.ext; intro ⟨ik, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      have ⟨hS13, hS13'⟩ := stepStmt_assign_pair "accumulator" (Op.full [BM, BN] (Op.const 0))
        s12 m acc0V (by simp [acc0V]; rfl) (by simp [Op.SafeAt])
      have ⟨hS13k, hS13k'⟩ := stepStmt_assign_pair "k_tiles"
        (Op.add NumericDType.int Broadcast.nil
          (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat K).castNatToInt (Op.constNat BK).castNatToInt)
          (Op.ne ComparableDType.int Broadcast.nil
            (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat K).castNatToInt (Op.constNat BK).castNatToInt)
            (Op.constInt 0)).boolToInt) s13 m
        (Tile.scalar (Int.ofNat (cdiv K BK))) (hCdivEval K BK s13 hBK) (by simp [Op.SafeAt])
      -- Read-only K-loop
      let loopInv (_ : Nat) (stL : BlockState) : Prop :=
        stL.regs .int [] "pid_m" = some (Tile.scalar (Int.ofNat pm)) ∧
        stL.regs .int [] "pid_n" = some (Tile.scalar (Int.ofNat pn)) ∧
        stL.regs .int [BM] "offs_am" = some offAmV ∧
        stL.regs .int [BN] "offs_bn" = some offBnV ∧
        stL.regs .int [BK] "lanes_k" = some lanesKV ∧
        ∃ vAcc, stL.regs .real [BM, BN] "accumulator" = some vAcc
      let loopBody : List Stmt :=
        [Stmt.assign .int [BK] "offs_k"
          (Op.add NumericDType.int Broadcast.scalarL
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k") (Op.constNat BK).castNatToInt)
            (Op.ref .int [BK] "lanes_k")),
         Stmt.assign .int [BK] "safe_k"
          ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "offs_k")
            (Op.constNat K).castNatToInt).where
            (Op.ref .int [BK] "offs_k") ((Op.constInt 0).broadcast [BK])),
         Stmt.assign .ptr [BM, BK] "a_ptrs"
          (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
            (Op.add NumericDType.int Broadcast.nil.consL.consR
              (Op.mul NumericDType.int Broadcast.scalarR
                (Op.expandDim (shape := [BM]) 1 (Op.ref .int [BM] "offs_am")) (Op.constNat stride_am).castNatToInt)
              (Op.mul NumericDType.int Broadcast.scalarR
                (Op.expandDim (shape := [BK]) 0 (Op.ref .int [BK] "safe_k")) (Op.constNat stride_ak).castNatToInt)).castIntToNat),
         Stmt.assign .ptr [BK, BN] "b_ptrs"
          (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
            (Op.add NumericDType.int Broadcast.nil.consL.consR
              (Op.mul NumericDType.int Broadcast.scalarR
                (Op.expandDim (shape := [BK]) 1 (Op.ref .int [BK] "safe_k")) (Op.constNat stride_bk).castNatToInt)
              (Op.mul NumericDType.int Broadcast.scalarR
                (Op.expandDim (shape := [BN]) 0 (Op.ref .int [BN] "offs_bn")) (Op.constNat stride_bn).castNatToInt)).castIntToNat),
         Stmt.assign .real [BM, BK] "a"
          (Op.load .real (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                (Op.lt ComparableDType.int Broadcast.scalarR
                  (Op.expandDim (shape := [BK]) 0 (Op.ref .int [BK] "offs_k")) (Op.constNat K).castNatToInt))
              ((Op.const 0.0).broadcast [BM, BK]))),
         Stmt.assign .real [BK, BN] "b"
          (Op.load .real (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                (Op.lt ComparableDType.int Broadcast.scalarR
                  (Op.expandDim (shape := [BK]) 1 (Op.ref .int [BK] "offs_k")) (Op.constNat K).castNatToInt))
              ((Op.const 0.0).broadcast [BK, BN]))),
         Stmt.assign .real [BM, BN] "accumulator"
          (Op.dotAcc .real .real .real (batch := [])
            (Op.ref .real [BM, BK] "a") (Op.ref .real [BK, BN] "b")
            (Op.ref .real [BM, BN] "accumulator"))]
      obtain ⟨sLoop, hLoop, hLoopMem, hLoopInv, hLoopM⟩ :=
        stepForRangeIntAux_readonly "k" loopBody
          (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx)
          loopInv (cdiv K BK)
          (by
            intro k stL _ ⟨hpmR, hpnR, hoffAmR, hoffBnR, hlanesKR, vAcc, hAccR⟩
            let t0 := stL.setReg "k" .int [] (Tile.scalar (Int.ofNat k))
            let offKKV : Tile .int [BK] := Tile.vec fun ik => Int.ofNat (k * BK + ik.val)
            let safeKV : Tile .int [BK] := Tile.vec fun ik =>
              Int.ofNat (if k * BK + ik.val < K then k * BK + ik.val else 0)
            have ⟨hB1, hB1M⟩ := stepStmt_assign_forall "offs_k"
              (Op.add NumericDType.int Broadcast.scalarL
                (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k") (Op.constNat BK).castNatToInt)
                (Op.ref .int [BK] "lanes_k")) t0 offKKV
              (by
                simp [t0, hlanesKR]
                apply Tile.ext; intro ⟨ik, u⟩; cases u
                simp only [offKKV, lanesKV, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, Int.ofNat_eq_natCast]
                norm_cast)
              (by simp [Op.SafeAt])
            let t1 := t0.setReg "offs_k" .int [BK] offKKV
            have ⟨hB2, hB2M⟩ := stepStmt_assign_forall "safe_k"
              ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "offs_k")
                (Op.constNat K).castNatToInt).where
                (Op.ref .int [BK] "offs_k") ((Op.constInt 0).broadcast [BK])) t1 safeKV
              (by
                simp [t1]
                apply Tile.ext; intro ⟨ik, u⟩; cases u
                simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, offKKV, safeKV,
                  Tile.vec, Int.ofNat_eq_natCast, Nat.cast_lt]
                by_cases hklt : k * BK + ik.val < K <;> simp [hklt])
              (by simp [Op.SafeAt])
            let t2 := t1.setReg "safe_k" .int [BK] safeKV
            let aPV : Tile .ptr [BM, BK] := ⟨fun ⟨im, ⟨ik, _⟩⟩ =>
              (a_ptr, ((pm * BM + im.val) % M) * stride_am +
                (if k * BK + ik.val < K then k * BK + ik.val else 0) * stride_ak)⟩
            let bPV : Tile .ptr [BK, BN] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
              (b_ptr, (if k * BK + ik.val < K then k * BK + ik.val else 0) * stride_bk +
                ((pn * BN + jn.val) % N) * stride_bn)⟩
            have ⟨hB3, hB3M⟩ := stepStmt_assign_forall "a_ptrs"
              (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
                (Op.add NumericDType.int Broadcast.nil.consL.consR
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BM]) 1 (Op.ref .int [BM] "offs_am")) (Op.constNat stride_am).castNatToInt)
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 0 (Op.ref .int [BK] "safe_k")) (Op.constNat stride_ak).castNatToInt)).castIntToNat)
              t2 aPV
              (by
                simp [t2, t1, t0, hoffAmR]
                apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
                simp only [Tile.ptrAdd, Tile.scalar, NumericDType.add, NumericDType.mul,
                  offAmV, safeKV, Tile.vec, aPV, Int.ofNat_eq_natCast, Broadcast.rightIndex]
                exact Prod.ext rfl (by simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]))
              (by simp [Op.SafeAt])
            let t3 := t2.setReg "a_ptrs" .ptr [BM, BK] aPV
            have ⟨hB4, hB4M⟩ := stepStmt_assign_forall "b_ptrs"
              (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
                (Op.add NumericDType.int Broadcast.nil.consL.consR
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 1 (Op.ref .int [BK] "safe_k")) (Op.constNat stride_bk).castNatToInt)
                  (Op.mul NumericDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BN]) 0 (Op.ref .int [BN] "offs_bn")) (Op.constNat stride_bn).castNatToInt)).castIntToNat)
              t3 bPV
              (by
                simp [t3, t2, t1, t0, hoffBnR]
                apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
                simp only [Tile.ptrAdd, Tile.scalar, NumericDType.add, NumericDType.mul,
                  offBnV, safeKV, Tile.vec, bPV, Int.ofNat_eq_natCast, Broadcast.rightIndex]
                exact Prod.ext rfl (by simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]))
              (by simp [Op.SafeAt])
            let t4 := t3.setReg "b_ptrs" .ptr [BK, BN] bPV
            let mkAV : Tile .bool [BM, BK] := ⟨fun ⟨_, ⟨ik, _⟩⟩ => decide (k * BK + ik.val < K)⟩
            let mkBV : Tile .bool [BK, BN] := ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (k * BK + ik.val < K)⟩
            have hEvalMkA : evalOp
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.lt ComparableDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 0 (Op.ref .int [BK] "offs_k")) (Op.constNat K).castNatToInt))
                t4 = some mkAV := by
              simp [t4, t3, t2, t1]
              apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
              simp only [Tile.remap, Tile.cop, ComparableDType.lt, offKKV, Tile.vec, mkAV,
                Broadcast.leftIndex, Tile.scalar, Int.ofNat_eq_natCast, Nat.cast_lt]
            obtain ⟨vA, hLoadA, hLoadAM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [BM, BK] "a_ptrs") _ ((Op.const 0.0).broadcast [BM, BK]) .zero
              (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx)
              t4 aPV mkAV ⟨fun _ => some (0.0 : ℝ)⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (by simp [t4, t3]) hEvalMkA
              (by simp only [evalOp_broadcast_l, evalOp_const, Option.bind_some, Tile.scalar])
              (by
                intro ⟨im, ⟨ik, u⟩⟩ hact; cases u
                simp only [mkAV, decide_eq_true_eq] at hact
                left; exact ⟨rfl, im, k * BK + ik.val, hact, by simp only [aPV, hact, ite_true]; rfl⟩)
            let t5 := t4.setReg "a" .real [BM, BK] vA
            have hEvalMkB : evalOp
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.lt ComparableDType.int Broadcast.scalarR
                    (Op.expandDim (shape := [BK]) 1 (Op.ref .int [BK] "offs_k")) (Op.constNat K).castNatToInt))
                t5 = some mkBV := by
              simp [t5, t4, t3, t2, t1]
              apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
              simp only [Tile.remap, Tile.cop, ComparableDType.lt, offKKV, Tile.vec, mkBV,
                Broadcast.leftIndex, Tile.scalar, Int.ofNat_eq_natCast, Nat.cast_lt]
            obtain ⟨vB, hLoadB, hLoadBM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [BK, BN] "b_ptrs") _ ((Op.const 0.0).broadcast [BK, BN]) .zero
              (readDom a_ptr b_ptr M N K stride_am stride_ak stride_bk stride_bn BM BN GM idx)
              t5 bPV mkBV ⟨fun _ => some (0.0 : ℝ)⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (by simp [t5, t4]) hEvalMkB
              (by simp only [evalOp_broadcast_l, evalOp_const, Option.bind_some, Tile.scalar])
              (by
                intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
                simp only [mkBV, decide_eq_true_eq] at hact
                right; exact ⟨rfl, jn, k * BK + ik.val, hact, by simp only [bPV, hact, ite_true]; rfl⟩)
            let t6 := t5.setReg "b" .real [BK, BN] vB
            let prodV := Tile.dot [] (M := BM) (K := BK) (N := BN)
              ⟨fun i => FloatDType.cast .real .real (vA.data i)⟩
              ⟨fun i => FloatDType.cast .real .real (vB.data i)⟩
            let vAcc' : Tile .real [BM, BN] :=
              ⟨fun i => FloatDType.cast .real .real (WithBot.realAdd (prodV.data i) (FloatDType.cast .real .real (vAcc.data i)))⟩
            let t7 := t6.setReg "accumulator" .real [BM, BN] vAcc'
            have hEvalAcc : evalOp
                (Op.dotAcc .real .real .real (batch := [])
                  (Op.ref .real [BM, BK] "a") (Op.ref .real [BK, BN] "b")
                  (Op.ref .real [BM, BN] "accumulator")) t6 = some vAcc' := by
              rw [evalOp_dotAcc_l]; simp [t6, t5, t4, t3, t2, t1, t0, hAccR, vAcc', prodV]
            have hSafeAcc : Op.SafeAt (fun _ => 0) t6
                (Op.dotAcc .real .real .real (batch := [])
                  (Op.ref .real [BM, BK] "a") (Op.ref .real [BK, BN] "b")
                  (Op.ref .real [BM, BN] "accumulator")) := by
              rw [safeAt_dotAcc]; simp [Op.SafeAt]
            have ⟨hB7, hB7M⟩ := stepStmt_assign_forall "accumulator" _ t6 vAcc' hEvalAcc hSafeAcc
            refine ⟨t7, ?_, rfl, ⟨?_, ?_, ?_, ?_, ?_, vAcc', ?_⟩, ?_⟩
            · have hB5 := (stepStmt_assign_eq_pair "a" _ t4 t4.mem vA hLoadA hLoadA).1
              have hB6 := (stepStmt_assign_eq_pair "b" _ t5 t5.mem vB hLoadB hLoadB).1
              exact (stepStmts.cons_some hB1).trans <| (stepStmts.cons_some hB2).trans <|
                (stepStmts.cons_some hB3).trans <| (stepStmts.cons_some hB4).trans <|
                (stepStmts.cons_some hB5).trans <| (stepStmts.cons_some hB6).trans <|
                (stepStmts.cons_some hB7).trans stepStmts.nil
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hpmR]
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hpnR]
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hoffAmR]
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hoffBnR]
            · simp [t7, t6, t5, t4, t3, t2, t1, t0, hlanesKR]
            · simp [t7]
            · intro m' hAg'
              have hB5' := (stepStmt_assign_eq_pair "a" _ t4 m' vA hLoadA
                (hLoadAM m' (by simpa [t4, t3, t2, t1, t0] using hAg'))).2
              have hB6' := (stepStmt_assign_eq_pair "b" _ t5 m' vB hLoadB
                (hLoadBM m' (by simpa [t5, t4, t3, t2, t1, t0] using hAg'))).2
              change stepStmts loopBody { t0 with mem := m' } = some { t7 with mem := m' }
              exact (stepStmts.cons_some (hB1M m')).trans <| (stepStmts.cons_some (hB2M m')).trans <|
                (stepStmts.cons_some (hB3M m')).trans <| (stepStmts.cons_some (hB4M m')).trans <|
                (stepStmts.cons_some hB5').trans <| (stepStmts.cons_some hB6').trans <|
                (stepStmts.cons_some (hB7M m')).trans stepStmts.nil)
          0 s13k (Nat.zero_le _)
          ⟨by simp [s13k, s13, s12, s11, s10, s9, s8],
           by simp [s13k, s13, s12, s11, s10, s9],
           by simp [s13k, s13, s12, s11, s10],
           by simp [s13k, s13, s12, s11],
           by simp [s13k, s13, s12],
           acc0V, by simp [s13k, s13]⟩
      rcases hLoopInv with ⟨hpmL, hpnL, _, _, _, vAccL, hAccL⟩
      -- Activation ifThen
      obtain ⟨sAct, vAccA, hAct, hAct', hActMem, _, _, _, hAccA, hActRegs⟩ :=
        stepStmt_leakyRelu_pair BM BN ACTIVATION sLoop m vAccL hAccL
      have hpmA : sAct.regs .int [] "pid_m" = some (Tile.scalar (Int.ofNat pm)) := by
        rw [hActRegs .int [] "pid_m" (by decide) (by decide) (by decide), hpmL]
      have hpnA : sAct.regs .int [] "pid_n" = some (Tile.scalar (Int.ofNat pn)) := by
        rw [hActRegs .int [] "pid_n" (by decide) (by decide) (by decide), hpnL]
      -- Epilogue
      let vC : Tile .fp16 [BM, BN] := ⟨fun i => FloatDType.cast .real .fp16 (vAccA.data i)⟩
      let s14 := sAct.setReg "c" .fp16 [BM, BN] vC
      let offCmV : Tile .int [BM] := Tile.vec fun i => Int.ofNat (pm * BM + i.val)
      let offCnV : Tile .int [BN] := Tile.vec fun j => Int.ofNat (pn * BN + j.val)
      let safeCmV : Tile .int [BM] := Tile.vec fun i => Int.ofNat (if pm * BM + i.val < M then pm * BM + i.val else 0)
      let safeCnV : Tile .int [BN] := Tile.vec fun j => Int.ofNat (if pn * BN + j.val < N then pn * BN + j.val else 0)
      let s15 := s14.setReg "offs_cm" .int [BM] offCmV
      let s16 := s15.setReg "offs_cn" .int [BN] offCnV
      let s17 := s16.setReg "safe_cm" .int [BM] safeCmV
      let s18 := s17.setReg "safe_cn" .int [BN] safeCnV
      let cPtrsV : Tile .ptr [BM, BN] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        (c_ptr, stride_cm * (if pm * BM + im.val < M then pm * BM + im.val else 0) +
                stride_cn * (if pn * BN + jn.val < N then pn * BN + jn.val else 0))⟩
      let s19 := s18.setReg "c_ptrs" .ptr [BM, BN] cPtrsV
      let cMaskV : Tile .bool [BM, BN] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        decide (pm * BM + im.val < M) && decide (pn * BN + jn.val < N)⟩
      let s20 := s19.setReg "c_mask" .bool [BM, BN] cMaskV
      have ⟨hS14, hS14'⟩ := stepStmt_assign_pair "c"
        (Op.castFloat .real .fp16 (Op.withPrecision .real .fp32 (Op.ref .real [BM, BN] "accumulator")))
        sAct m vC
        (by rw [evalOp_castFloat, evalOp_withPrecision_l]; simp [hAccA, vC])
        (by rw [safeAt_castFloat, safeAt_withPrecision]; simp [Op.SafeAt])
      have ⟨hS15, hS15'⟩ := stepStmt_assign_pair "offs_cm"
        (Op.add NumericDType.int Broadcast.scalarL
          (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m") (Op.constInt (Int.ofNat BM)))
          (Op.arange BM).castNatToInt) s14 m offCmV
        (by
          simp [s14, hpmA]
          apply Tile.ext; intro ⟨im, u⟩; cases u
          simp only [offCmV, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, Int.ofNat_eq_natCast]
          norm_cast)
        (by simp [Op.SafeAt])
      have ⟨hS16, hS16'⟩ := stepStmt_assign_pair "offs_cn"
        (Op.add NumericDType.int Broadcast.scalarL
          (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n") (Op.constInt (Int.ofNat BN)))
          (Op.arange BN).castNatToInt) s15 m offCnV
        (by
          simp [s15, s14, hpnA]
          apply Tile.ext; intro ⟨jn, u⟩; cases u
          simp only [offCnV, Tile.vec, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, Int.ofNat_eq_natCast]
          norm_cast)
        (by simp [Op.SafeAt])
      have ⟨hS17, hS17'⟩ := stepStmt_assign_pair "safe_cm"
        ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BM] "offs_cm")
          (Op.constNat M).castNatToInt).where (Op.ref .int [BM] "offs_cm") ((Op.constInt 0).broadcast [BM]))
        s16 m safeCmV
        (by
          simp [s16, s15]
          apply Tile.ext; intro ⟨im, u⟩; cases u
          simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, offCmV, safeCmV,
            Tile.vec, Int.ofNat_eq_natCast, Nat.cast_lt]
          by_cases hmlt : pm * BM + im.val < M <;> simp [hmlt])
        (by simp [Op.SafeAt])
      have ⟨hS18, hS18'⟩ := stepStmt_assign_pair "safe_cn"
        ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BN] "offs_cn")
          (Op.constNat N).castNatToInt).where (Op.ref .int [BN] "offs_cn") ((Op.constInt 0).broadcast [BN]))
        s17 m safeCnV
        (by
          simp [s17, s16]
          apply Tile.ext; intro ⟨jn, u⟩; cases u
          simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, offCnV, safeCnV,
            Tile.vec, Int.ofNat_eq_natCast, Nat.cast_lt]
          by_cases hnlt : pn * BN + jn.val < N <;> simp [hnlt])
        (by simp [Op.SafeAt])
      have ⟨hS19, hS19'⟩ := stepStmt_assign_pair "c_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr)
          (Op.add NumericDType.int Broadcast.nil.consL.consR
            (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat stride_cm).castNatToInt
              (Op.expandDim (shape := [BM]) 1 (Op.ref .int [BM] "safe_cm")))
            (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat stride_cn).castNatToInt
              (Op.expandDim (shape := [BN]) 0 (Op.ref .int [BN] "safe_cn")))).castIntToNat)
        s18 m cPtrsV
        (by
          simp [s18, s17]
          apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.scalar, NumericDType.add, NumericDType.mul,
            safeCmV, safeCnV, Tile.vec, cPtrsV, Int.ofNat_eq_natCast, Broadcast.rightIndex]
          exact Prod.ext rfl (by simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]))
        (by simp [Op.SafeAt])
      have ⟨hS20, hS20'⟩ := stepStmt_assign_pair "c_mask"
        (Op.boolAnd Broadcast.nil.consL.consR
          (Op.lt ComparableDType.int Broadcast.scalarR
            (Op.expandDim (shape := [BM]) 1 (Op.ref .int [BM] "offs_cm")) (Op.constNat M).castNatToInt)
          (Op.lt ComparableDType.int Broadcast.scalarR
            (Op.expandDim (shape := [BN]) 0 (Op.ref .int [BN] "offs_cn")) (Op.constNat N).castNatToInt))
        s19 m cMaskV
        (by
          simp [s19, s18, s17, s16, s15]
          apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp only [cMaskV, offCmV, offCnV, Tile.vec, Tile.bop, Tile.cop, ComparableDType.lt,
            Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, Nat.cast_lt])
        (by simp [Op.SafeAt])
      obtain ⟨F, F', hStore, hStore', hW, _, _, _, _, _, _, _, _, _, hEq⟩ :=
        stepStmt_store_ptr_mask_structural
          (Op.ref .ptr [BM, BN] "c_ptrs") (Op.ref .fp16 [BM, BN] "c") (Op.ref .bool [BM, BN] "c_mask")
          (own c_ptr M N stride_cm stride_cn BM BN GM idx)
          s20 m cPtrsV vC cMaskV
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          (by simp [s20, s19]) (by simp [s20, s19, s18, s17, s16, s15, s14]) (by simp [s20])
          (by
            intro ⟨im, ⟨jn, u⟩⟩ hact; cases u
            simp only [cMaskV, Bool.and_eq_true, decide_eq_true_eq] at hact
            exact ⟨rfl, im, jn, hact.1, hact.2, by simp only [cPtrsV, hact.1, hact.2, ite_true]; rfl⟩)
          (by
            intro r o ⟨hr, im, jn, hm, hn, ho⟩
            change pm * BM + im.val < M at hm
            change pn * BN + jn.val < N at hn
            change o = stride_cm * (pm * BM + im.val) + stride_cn * (pn * BN + jn.val) at ho
            refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, ?_, ?_⟩
            · simp only [cMaskV, hm, hn, decide_true, Bool.and_self]
            · exact Prod.ext hr.symm (by simp only [cPtrsV, hm, hn, ite_true]; exact ho.symm))
      have hLoopStep : stepStmt (Stmt.forRangeInt "k" (Op.constInt (Int.ofNat 0))
          (Op.ref .int [] "k_tiles") (Op.constNat 1) loopBody) s13k = some sLoop := by
        rw [stepStmt]; simp only [evalOp_constInt_l, evalOp_ref, s13k, BlockState.setReg_same,
          evalOp_constNat]
        exact hLoop
      have hLoopStep' : stepStmt (Stmt.forRangeInt "k" (Op.constInt (Int.ofNat 0))
          (Op.ref .int [] "k_tiles") (Op.constNat 1) loopBody) { s13k with mem := m } =
          some { sLoop with mem := m } := by
        rw [stepStmt]; simp only [evalOp_constInt_l, evalOp_ref, s13k, BlockState.setReg,
          evalOp_constNat, dite_true]
        exact hLoopM m (by simpa [s13k, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3a, s3, s2, s1,
          sc9, sc8, sc7, sc6, sc5, sc4, sc3, sc2, sc1] using hAgree)
      refine ⟨F, F', ?_, ?_, ?_, hEq⟩
      · rw [stepStmts.cons_some hC1, stepStmts.cons_some hC2, stepStmts.cons_some hC3,
            stepStmts.cons_some hC4, stepStmts.cons_some hC5, stepStmts.cons_some hC6,
            stepStmts.cons_some hC7, stepStmts.cons_some hC8, stepStmts.cons_some hC9,
            stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
            stepStmts.cons_some hS3a, stepStmts.cons_some hS4, stepStmts.cons_some hS5,
            stepStmts.cons_some hS6, stepStmts.cons_some hS7, stepStmts.cons_some hS8,
            stepStmts.cons_some hS9, stepStmts.cons_some hS10, stepStmts.cons_some hS11,
            stepStmts.cons_some hS12, stepStmts.cons_some hS13, stepStmts.cons_some hS13k]
        erw [stepStmts.cons_some hLoopStep]
        rw [stepStmts.cons_some hAct]
        erw [stepStmts.cons_some hS14, stepStmts.cons_some hS15, stepStmts.cons_some hS16,
            stepStmts.cons_some hS17, stepStmts.cons_some hS18, stepStmts.cons_some hS19,
            stepStmts.cons_some hS20, stepStmts.cons_some hStore]
        exact stepStmts.nil
      · rw [stepStmts.cons_some hC1', stepStmts.cons_some hC2', stepStmts.cons_some hC3',
            stepStmts.cons_some hC4', stepStmts.cons_some hC5', stepStmts.cons_some hC6',
            stepStmts.cons_some hC7', stepStmts.cons_some hC8', stepStmts.cons_some hC9',
            stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
            stepStmts.cons_some hS3a', stepStmts.cons_some hS4', stepStmts.cons_some hS5',
            stepStmts.cons_some hS6', stepStmts.cons_some hS7', stepStmts.cons_some hS8',
            stepStmts.cons_some hS9', stepStmts.cons_some hS10', stepStmts.cons_some hS11',
            stepStmts.cons_some hS12', stepStmts.cons_some hS13', stepStmts.cons_some hS13k']
        erw [stepStmts.cons_some hLoopStep']
        rw [stepStmts.cons_some hAct']
        erw [stepStmts.cons_some hS14', stepStmts.cons_some hS15', stepStmts.cons_some hS16',
            stepStmts.cons_some hS17', stepStmts.cons_some hS18', stepStmts.cons_some hS19',
            stepStmts.cons_some hS20', stepStmts.cons_some hStore']
        exact stepStmts.nil
      · intro r o hnot
        have h1 := hW r o hnot
        have h2 : s20.mem r o = st0.mem r o := by
          simp only [s20, s19, s18, s17, s16, s15, s14, BlockState.setReg, hActMem, hLoopMem,
            s13k, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3a, s3, s2, s1,
            sc9, sc8, sc7, sc6, sc5, sc4, sc3, sc2, sc1]
        exact h2.symm.trans h1
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne ⟨r, o⟩
      ⟨_, im₁, jn₁, hm₁, hn₁, ho₁⟩ ⟨_, im₂, jn₂, hm₂, hn₂, ho₂⟩
    dsimp only at ho₁ ho₂ hm₁ hn₁ hm₂ hn₂
    have ho₁' : o = (swizzleM2 (cdiv M BM) (cdiv N BN) agm (idx₁.toPids 0) * BM + im₁.val) * stride_cm +
        (swizzleN (cdiv M BM) (cdiv N BN) agm (idx₁.toPids 0) * BN + jn₁.val) * stride_cn := by
      rw [ho₁]; ring
    have ho₂' : o = (swizzleM2 (cdiv M BM) (cdiv N BN) agm (idx₂.toPids 0) * BM + im₂.val) * stride_cm +
        (swizzleN (cdiv M BM) (cdiv N BN) agm (idx₂.toPids 0) * BN + jn₂.val) * stride_cn := by
      rw [ho₂]; ring
    have hrc := hLayout _ _ _ _ hm₁ hn₁ hm₂ hn₂ (ho₁'.symm.trans ho₂')
    have hpm := (block_coord_inj im₁.isLt im₂.isLt hrc.1).1
    have hpn := (block_coord_inj jn₁.isLt jn₂.isLt hrc.2).1
    have hpid := swizzle2_inj hNN hAgmPos (grid1_pid0_lt idx₁) (grid1_pid0_lt idx₂) hpm hpn
    exact hne (grid1_ext hpid)

end Row8MatmulLeakyreluFp8

/-! ## Section 6: Row 2 — `matmul_triton1` -/

namespace Row2MatmulTriton1

open VeriTile.Bench.Repairs.MatmulTriton1.Kernel
open VeriTile.Bench.Repairs.MatmulTriton1.Revision001

/-- 64-bit unsigned no-wrap bounds for `matmul_triton1`'s `tl.uint64` arithmetic. -/
structure ValidU64 (p : Core.Parameters) : Prop where
  rows_pos : 0 < p.rows
  cols_pos : 0 < p.columns
  bm_pos : 0 < p.blockRows
  bk_pos : 0 < p.blockInner
  bn_pos : 0 < p.blockColumns
  rows_lt : p.rows < 2 ^ 64
  inner_lt : p.innerSize < 2 ^ 64
  cols_lt : p.columns < 2 ^ 64
  inRow_lt : p.inputRow < 2 ^ 64
  inInner_lt : p.inputInner < 2 ^ 64
  wtInner_lt : p.weightInner < 2 ^ 64
  wtCol_lt : p.weightColumn < 2 ^ 64
  outRow_lt : p.outputRow < 2 ^ 64
  outCol_lt : p.outputColumn < 2 ^ 64
  bm_lt : p.blockRows < 2 ^ 64
  bk_lt : p.blockInner < 2 ^ 64
  bn_lt : p.blockColumns < 2 ^ 64
  grid_lt : cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns < 2 ^ 64
  xRow_lt : cdiv p.rows p.blockRows * p.blockRows * p.inputRow < 2 ^ 64
  xK_lt : p.blockInner * p.inputInner < 2 ^ 64
  yK_lt : p.blockInner * p.weightInner < 2 ^ 64
  yCol_lt : cdiv p.columns p.blockColumns * p.blockColumns * p.weightColumn < 2 ^ 64
  zRow_lt : cdiv p.rows p.blockRows * p.blockRows * p.outputRow < 2 ^ 64
  zCol_lt : cdiv p.columns p.blockColumns * p.blockColumns * p.outputColumn < 2 ^ 64

/-- Per-program owned output footprint for `matmul_triton1`: active in-bounds `[blockRows, blockColumns]`
tile of `p.output` at row-major coordinates `(pid / num_n_blocks, pid % num_n_blocks)`. -/
def own (p : Core.Parameters)
    (idx : GridIndex ⟨[cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns]⟩) : WriteFootprint :=
  let pid := idx.toPids 0
  let numN := cdiv p.columns p.blockColumns
  let mb := pid / numN
  let nb := pid % numN
  fun a =>
    a.1 = p.output ∧
    ∃ im : Fin p.blockRows, ∃ jn : Fin p.blockColumns,
      mb * p.blockRows + im.val < p.rows ∧
      nb * p.blockColumns + jn.val < p.columns ∧
      a.2 = (mb * p.blockRows + im.val) * p.outputRow +
            (nb * p.blockColumns + jn.val) * p.outputColumn

/-- Tight per-program read domain for `matmul_triton1`: strictly the active in-bounds rows
`[mb * blockRows, (mb+1) * blockRows)` of `p.input` and columns `[nb * blockColumns, (nb+1) * blockColumns)`
of `p.weight` across `k < p.innerSize`. -/
def readDom (p : Core.Parameters)
    (idx : GridIndex ⟨[cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns]⟩) : WriteFootprint :=
  let pid := idx.toPids 0
  let numN := cdiv p.columns p.blockColumns
  let mb := pid / numN
  let nb := pid % numN
  fun a =>
    (a.1 = p.input ∧
      ∃ im : Fin p.blockRows, ∃ k : Nat,
        mb * p.blockRows + im.val < p.rows ∧ k < p.innerSize ∧
        a.2 = (mb * p.blockRows + im.val) * p.inputRow + k * p.inputInner) ∨
    (a.1 = p.weight ∧
      ∃ jn : Fin p.blockColumns, ∃ k : Nat,
        nb * p.blockColumns + jn.val < p.columns ∧ k < p.innerSize ∧
        a.2 = k * p.weightInner + (nb * p.blockColumns + jn.val) * p.weightColumn)

/-- `matmul_triton1`'s quoted `Kernel.source` projects cleanly through `toAlgorithm?`. -/
theorem matmul_triton1_toAlgorithm_ok (p : Core.Parameters) :
    let ck := source p
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  simp [source, bodyKernel, arguments, ComputeKernel.withScalarArguments, ComputeKernel.surfaceBody,
    ScalarArgument.statement, ScalarArgument.integer,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind, List.map]

/-- In-bounds write footprint for `matmul_triton1`: every active write targets `p.output`
strictly below `stride2DExtent p.rows p.columns p.outputRow p.outputColumn`. -/
theorem matmul_triton1_foot_inBounds (p : Core.Parameters)
    (hStrides : Valid2DStrides p.rows p.columns p.outputRow p.outputColumn) :
    ∀ idx r o, own p idx (r, o) →
      r = p.output ∧ o < stride2DExtent p.rows p.columns p.outputRow p.outputColumn := by
  intro idx r o ⟨hr, _, _, hm, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho]; exact hStrides.offset_lt hm hn⟩

/-- Full structural opaque-FP contract for `matmul_triton1` directly on
`MatmulTriton1.Kernel.source.toAlgKernel`. -/

theorem matmul_triton1_structural (p : Core.Parameters) (hV : ValidU64 p)
    (hStrides : Valid2DStrides p.rows p.columns p.outputRow p.outputColumn)
    (s : BlockState) :
    GridStructural (source p).toAlgKernel
      ⟨[cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns]⟩
      (own p) (readDom p) s ∧
    (∀ idx r o, own p idx (r, o) →
      r = p.output ∧ o < stride2DExtent p.rows p.columns p.outputRow p.outputColumn) := by
  refine ⟨?_, matmul_triton1_foot_inBounds p hStrides⟩
  have hLayout : Layout2DInjective p.rows p.columns p.outputRow p.outputColumn := hStrides.toLayout
  have hNN : 0 < cdiv p.columns p.blockColumns := cdiv_pos hV.cols_pos hV.bn_pos
  apply GridStructural.ofProgram
  · intro st idx _ _
    set st0 := st.withGridIndex idx
    set pid := idx.toPids 0
    have hpidLt : pid < cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns := grid1_pid0_lt idx
    have hst0_p0 : st0.pids 0 = pid :=
      BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_one⟩
    let nM := cdiv p.rows p.blockRows
    let nN := cdiv p.columns p.blockColumns
    let mb := pid / nN
    let nb := pid % nN
    have hmbLt : mb < nM := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hpidLt)
    have hnbLt : nb < nN := Nat.mod_lt pid hNN
    have hmbCoordLt : ∀ im : Fin p.blockRows, mb * p.blockRows + im.val < nM * p.blockRows := by
      intro im
      have h1 : (mb + 1) * p.blockRows ≤ nM * p.blockRows := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hmbLt)
      rw [Nat.succ_mul] at h1; omega
    have hnbCoordLt : ∀ jn : Fin p.blockColumns, nb * p.blockColumns + jn.val < nN * p.blockColumns := by
      intro jn
      have h1 : (nb + 1) * p.blockColumns ≤ nN * p.blockColumns := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hnbLt)
      rw [Nat.succ_mul] at h1; omega
    let ck := source p
    change ProgramStructural ck.toAlgKernel (own p idx) (readDom p idx) st0
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom p idx (r, o) → m r o = st0.mem r o) →
        ∃ F F', exec ck.toAlgKernel st0 = some F ∧
          exec ck.toAlgKernel { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own p idx) st0 F ∧
          ∀ r o, own p idx (r, o) → F'.mem r o = F.mem r o := by
      intro m hAgree
      unfold exec ck source bodyKernel arguments
      simp only [ComputeKernel.withScalarArguments, ComputeKernel.surfaceBody,
        ScalarArgument.statement, ScalarArgument.integer,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.map, List.cons_append, List.nil_append]
      -- 9 scalar argument binds (Int)
      let a1 := st0.setReg "m_size" .int [] (Tile.scalar (p.rows : Int))
      let a2 := a1.setReg "k_size" .int [] (Tile.scalar (p.innerSize : Int))
      let a3 := a2.setReg "n_size" .int [] (Tile.scalar (p.columns : Int))
      let a4 := a3.setReg "stride_xm" .int [] (Tile.scalar (p.inputRow : Int))
      let a5 := a4.setReg "stride_xk" .int [] (Tile.scalar (p.inputInner : Int))
      let a6 := a5.setReg "stride_yk" .int [] (Tile.scalar (p.weightInner : Int))
      let a7 := a6.setReg "stride_yn" .int [] (Tile.scalar (p.weightColumn : Int))
      let a8 := a7.setReg "stride_zm" .int [] (Tile.scalar (p.outputRow : Int))
      let a9 := a8.setReg "stride_zn" .int [] (Tile.scalar (p.outputColumn : Int))
      have ⟨hA1, hA1'⟩ := stepStmt_assign_pair "m_size" (Op.constInt (p.rows : Int)) st0 m (Tile.scalar (p.rows : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA2, hA2'⟩ := stepStmt_assign_pair "k_size" (Op.constInt (p.innerSize : Int)) a1 m (Tile.scalar (p.innerSize : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA3, hA3'⟩ := stepStmt_assign_pair "n_size" (Op.constInt (p.columns : Int)) a2 m (Tile.scalar (p.columns : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA4, hA4'⟩ := stepStmt_assign_pair "stride_xm" (Op.constInt (p.inputRow : Int)) a3 m (Tile.scalar (p.inputRow : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA5, hA5'⟩ := stepStmt_assign_pair "stride_xk" (Op.constInt (p.inputInner : Int)) a4 m (Tile.scalar (p.inputInner : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA6, hA6'⟩ := stepStmt_assign_pair "stride_yk" (Op.constInt (p.weightInner : Int)) a5 m (Tile.scalar (p.weightInner : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA7, hA7'⟩ := stepStmt_assign_pair "stride_yn" (Op.constInt (p.weightColumn : Int)) a6 m (Tile.scalar (p.weightColumn : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA8, hA8'⟩ := stepStmt_assign_pair "stride_zm" (Op.constInt (p.outputRow : Int)) a7 m (Tile.scalar (p.outputRow : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA9, hA9'⟩ := stepStmt_assign_pair "stride_zn" (Op.constInt (p.outputColumn : Int)) a8 m (Tile.scalar (p.outputColumn : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      -- 9 uint64 casts
      let u1 := a9.setReg "m_size" .nat [] (Tile.scalar p.rows)
      let u2 := u1.setReg "k_size" .nat [] (Tile.scalar p.innerSize)
      let u3 := u2.setReg "n_size" .nat [] (Tile.scalar p.columns)
      let u4 := u3.setReg "stride_xm" .nat [] (Tile.scalar p.inputRow)
      let u5 := u4.setReg "stride_xk" .nat [] (Tile.scalar p.inputInner)
      let u6 := u5.setReg "stride_yk" .nat [] (Tile.scalar p.weightInner)
      let u7 := u6.setReg "stride_yn" .nat [] (Tile.scalar p.weightColumn)
      let u8 := u7.setReg "stride_zm" .nat [] (Tile.scalar p.outputRow)
      let u9 := u8.setReg "stride_zn" .nat [] (Tile.scalar p.outputColumn)
      have ⟨hU1, hU1'⟩ := stepStmt_assign_pair "m_size" (Op.intToUnsigned 64 (Op.ref .int [] "m_size")) a9 m (Tile.scalar p.rows)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "m_size") a9 (Tile.scalar (Int.ofNat p.rows)) (by simp [a9, a8, a7, a6, a5, a4, a3, a2, a1]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.rows_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU2, hU2'⟩ := stepStmt_assign_pair "k_size" (Op.intToUnsigned 64 (Op.ref .int [] "k_size")) u1 m (Tile.scalar p.innerSize)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "k_size") u1 (Tile.scalar (Int.ofNat p.innerSize)) (by simp [u1, a9, a8, a7, a6, a5, a4, a3, a2]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.inner_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU3, hU3'⟩ := stepStmt_assign_pair "n_size" (Op.intToUnsigned 64 (Op.ref .int [] "n_size")) u2 m (Tile.scalar p.columns)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "n_size") u2 (Tile.scalar (Int.ofNat p.columns)) (by simp [u2, u1, a9, a8, a7, a6, a5, a4, a3]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.cols_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU4, hU4'⟩ := stepStmt_assign_pair "stride_xm" (Op.intToUnsigned 64 (Op.ref .int [] "stride_xm")) u3 m (Tile.scalar p.inputRow)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_xm") u3 (Tile.scalar (Int.ofNat p.inputRow)) (by simp [u3, u2, u1, a9, a8, a7, a6, a5, a4]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.inRow_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU5, hU5'⟩ := stepStmt_assign_pair "stride_xk" (Op.intToUnsigned 64 (Op.ref .int [] "stride_xk")) u4 m (Tile.scalar p.inputInner)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_xk") u4 (Tile.scalar (Int.ofNat p.inputInner)) (by simp [u4, u3, u2, u1, a9, a8, a7, a6, a5]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.inInner_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU6, hU6'⟩ := stepStmt_assign_pair "stride_yk" (Op.intToUnsigned 64 (Op.ref .int [] "stride_yk")) u5 m (Tile.scalar p.weightInner)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_yk") u5 (Tile.scalar (Int.ofNat p.weightInner)) (by simp [u5, u4, u3, u2, u1, a9, a8, a7, a6]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.wtInner_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU7, hU7'⟩ := stepStmt_assign_pair "stride_yn" (Op.intToUnsigned 64 (Op.ref .int [] "stride_yn")) u6 m (Tile.scalar p.weightColumn)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_yn") u6 (Tile.scalar (Int.ofNat p.weightColumn)) (by simp [u6, u5, u4, u3, u2, u1, a9, a8, a7]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.wtCol_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU8, hU8'⟩ := stepStmt_assign_pair "stride_zm" (Op.intToUnsigned 64 (Op.ref .int [] "stride_zm")) u7 m (Tile.scalar p.outputRow)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_zm") u7 (Tile.scalar (Int.ofNat p.outputRow)) (by simp [u7, u6, u5, u4, u3, u2, u1, a9, a8]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.outRow_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU9, hU9'⟩ := stepStmt_assign_pair "stride_zn" (Op.intToUnsigned 64 (Op.ref .int [] "stride_zn")) u8 m (Tile.scalar p.outputColumn)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_zn") u8 (Tile.scalar (Int.ofNat p.outputColumn)) (by simp [u8, u7, u6, u5, u4, u3, u2, u1, a9]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.outCol_lt⟩)) (by simp [Op.SafeAt])
      -- pid, num_n_blocks, m_block, n_block, offsets, ptrs, z
      let s1 := u9.setReg "pid" .nat [] (Tile.scalar pid)
      let s2 := s1.setReg "num_n_blocks" .nat [] (Tile.scalar nN)
      let s3 := s2.setReg "m_block" .nat [] (Tile.scalar mb)
      let s4 := s3.setReg "n_block" .nat [] (Tile.scalar nb)
      let mOffV : Tile .nat [p.blockRows] := Tile.vec fun i => i.val + mb * p.blockRows
      let nOffV : Tile .nat [p.blockColumns] := Tile.vec fun j => j.val + nb * p.blockColumns
      let kOffV : Tile .nat [p.blockInner] := Tile.vec fun k => k.val
      let s5 := s4.setReg "m_offsets" .nat [p.blockRows] mOffV
      let s6 := s5.setReg "n_offsets" .nat [p.blockColumns] nOffV
      let s7 := s6.setReg "k_offsets" .nat [p.blockInner] kOffV
      let xPtrsV (k : Nat) : Tile .ptr [p.blockRows, p.blockInner] := ⟨fun ⟨im, ⟨ik, _⟩⟩ =>
        (p.input, (mb * p.blockRows + im.val) * p.inputRow + (k * p.blockInner + ik.val) * p.inputInner)⟩
      let yPtrsV (k : Nat) : Tile .ptr [p.blockInner, p.blockColumns] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
        (p.weight, (k * p.blockInner + ik.val) * p.weightInner + (nb * p.blockColumns + jn.val) * p.weightColumn)⟩
      let zPtrsV : Tile .ptr [p.blockRows, p.blockColumns] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        (p.output, (mb * p.blockRows + im.val) * p.outputRow + (nb * p.blockColumns + jn.val) * p.outputColumn)⟩
      let s8 := s7.setReg "x_ptrs" .ptr [p.blockRows, p.blockInner] (xPtrsV 0)
      let s9 := s8.setReg "y_ptrs" .ptr [p.blockInner, p.blockColumns] (yPtrsV 0)
      let s10 := s9.setReg "z_ptrs" .ptr [p.blockRows, p.blockColumns] zPtrsV
      let z0V : Tile .real [p.blockRows, p.blockColumns] := ⟨fun _ => (0 : WithBot ℝ)⟩
      let s11 := s10.setReg "z" .real [p.blockRows, p.blockColumns] z0V
      have ⟨hS1, hS1'⟩ := stepStmt_assign_pair "pid" (Op.natToUnsigned 64 (Op.programId 0)) u9 m (Tile.scalar pid)
        (evalOp_natToUnsigned_64_of_lt _ u9 (Tile.scalar pid)
          (by simp only [evalOp_programId, u9, u8, u7, u6, u5, u4, u3, u2, u1, a9, a8, a7, a6, a5, a4, a3, a2, a1, BlockState.setReg, hst0_p0])
          (fun _ => Nat.lt_trans hpidLt hV.grid_lt)) (by simp [Op.SafeAt])
      have ⟨hS2, hS2'⟩ := stepStmt_assign_pair "num_n_blocks"
        (Op.div NumericDType.nat Broadcast.nil
          (Op.sub NumericDType.nat Broadcast.nil
            (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "n_size") (Op.constNat p.blockColumns))
            (Op.constNat 1))
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat p.blockColumns) (Op.constNat 0)).natRequire
            (Op.constNat p.blockColumns)))
        s1 m (Tile.scalar nN)
        (by
          have hreq := evalOp_natRequire_ne_zero (Op.constNat p.blockColumns) s1 p.blockColumns (by simp) hV.bn_pos
          simp only [evalOp_div, evalOp_sub, evalOp_add, evalOp_constNat, evalOp_ref, s1, u9, u8, u7, u6, u5, u4, u3,
            hreq]
          rfl) (by simp [Op.SafeAt])
      have ⟨hS3, hS3'⟩ := stepStmt_assign_pair "m_block"
        (Op.floorDiv IntegralDType.nat Broadcast.nil (Op.ref .nat [] "pid")
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "num_n_blocks") (Op.constNat 0)).natRequire
            (Op.ref .nat [] "num_n_blocks")))
        s2 m (Tile.scalar mb)
        (by
          have hreq := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_n_blocks") s2 nN (by simp [s2]) hNN
          simp only [evalOp_floorDiv_l, evalOp_ref, s2, s1, 
            hreq, Option.bind_some]
          rfl) (by simp [Op.SafeAt])
      have ⟨hS4, hS4'⟩ := stepStmt_assign_pair "n_block"
        (Op.mod IntegralDType.nat Broadcast.nil (Op.ref .nat [] "pid")
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "num_n_blocks") (Op.constNat 0)).natRequire
            (Op.ref .nat [] "num_n_blocks")))
        s3 m (Tile.scalar nb)
        (by
          have hreq := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_n_blocks") s3 nN (by simp [s3, s2]) hNN
          simp only [evalOp_mod_l, evalOp_ref, s3, s2, s1, 
            hreq, Option.bind_some]
          rfl) (by simp [Op.SafeAt])
      have ⟨hS5, hS5'⟩ := stepStmt_assign_pair "m_offsets"
        (Op.add NumericDType.nat Broadcast.scalarR (Op.natToUnsigned 64 (Op.arange p.blockRows))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "m_block") (Op.constNat p.blockRows)))
        s4 m mOffV
        (by
          have har := evalOp_natToUnsigned_64_of_lt (Op.arange p.blockRows) s4 (Tile.vec fun i => i.val)
            (by simp) (fun ⟨i, _⟩ => Nat.lt_trans i.isLt hV.bm_lt)
          rw [evalOp_add, har]; simp [s4, s3]; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "n_offsets"
        (Op.add NumericDType.nat Broadcast.scalarR (Op.natToUnsigned 64 (Op.arange p.blockColumns))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "n_block") (Op.constNat p.blockColumns)))
        s5 m nOffV
        (by
          have har := evalOp_natToUnsigned_64_of_lt (Op.arange p.blockColumns) s5 (Tile.vec fun j => j.val)
            (by simp) (fun ⟨j, _⟩ => Nat.lt_trans j.isLt hV.bn_lt)
          rw [evalOp_add, har]; simp [s5, s4]; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "k_offsets" (Op.natToUnsigned 64 (Op.arange p.blockInner))
        s6 m kOffV
        (evalOp_natToUnsigned_64_of_lt (Op.arange p.blockInner) s6 kOffV (by simp [kOffV])
          (fun ⟨ik, _⟩ => Nat.lt_trans ik.isLt hV.bk_lt))
        (by simp [Op.SafeAt])
      have ⟨hS8, hS8'⟩ := stepStmt_assign_pair "x_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase p.input)
          (Op.add NumericDType.nat Broadcast.nil.consL.consR
            (Op.mod IntegralDType.nat Broadcast.scalarR
              (Op.mul NumericDType.nat Broadcast.scalarR
                (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "m_offsets"))
                (Op.ref .nat [] "stride_xm")) (Op.constNat 18446744073709551616))
            (Op.mod IntegralDType.nat Broadcast.scalarR
              (Op.mul NumericDType.nat Broadcast.scalarR
                (Op.expandDim (shape := [p.blockInner]) 0 (Op.ref .nat [p.blockInner] "k_offsets"))
                (Op.ref .nat [] "stride_xk")) (Op.constNat 18446744073709551616))))
        s7 m (xPtrsV 0)
        (by
          simp [s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4]
          apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul,
            IntegralDType.mod, mOffV, kOffV, Tile.vec, xPtrsV, Broadcast.leftIndex, Broadcast.rightIndex, Nat.zero_add, Nat.zero_mul]
          have h1 : (im.val + mb * p.blockRows) * p.inputRow < 18446744073709551616 := by
            have hlt := hmbCoordLt im
            have : (im.val + mb * p.blockRows) * p.inputRow ≤ nM * p.blockRows * p.inputRow :=
              Nat.mul_le_mul_right _ (by omega)
            exact Nat.lt_of_le_of_lt this hV.xRow_lt
          have h2 : ik.val * p.inputInner < 18446744073709551616 := by
            have : ik.val * p.inputInner ≤ p.blockInner * p.inputInner := Nat.mul_le_mul_right _ (Nat.le_of_lt ik.isLt)
            exact Nat.lt_of_le_of_lt this hV.xK_lt
          rw [Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]
          exact Prod.ext rfl (by ring))
        (by simp [Op.SafeAt])
      have ⟨hS9, hS9'⟩ := stepStmt_assign_pair "y_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase p.weight)
          (Op.add NumericDType.nat Broadcast.nil.consL.consR
            (Op.mod IntegralDType.nat Broadcast.scalarR
              (Op.mul NumericDType.nat Broadcast.scalarR
                (Op.expandDim (shape := [p.blockInner]) 1 (Op.ref .nat [p.blockInner] "k_offsets"))
                (Op.ref .nat [] "stride_yk")) (Op.constNat 18446744073709551616))
            (Op.mod IntegralDType.nat Broadcast.scalarR
              (Op.mul NumericDType.nat Broadcast.scalarR
                (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "n_offsets"))
                (Op.ref .nat [] "stride_yn")) (Op.constNat 18446744073709551616))))
        s8 m (yPtrsV 0)
        (by
          simp [s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6]
          apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul,
            IntegralDType.mod, nOffV, kOffV, Tile.vec, yPtrsV, Broadcast.leftIndex, Broadcast.rightIndex, Nat.zero_add, Nat.zero_mul]
          have h1 : ik.val * p.weightInner < 18446744073709551616 := by
            have : ik.val * p.weightInner ≤ p.blockInner * p.weightInner := Nat.mul_le_mul_right _ (Nat.le_of_lt ik.isLt)
            exact Nat.lt_of_le_of_lt this hV.yK_lt
          have h2 : (jn.val + nb * p.blockColumns) * p.weightColumn < 18446744073709551616 := by
            have hlt := hnbCoordLt jn
            have : (jn.val + nb * p.blockColumns) * p.weightColumn ≤ nN * p.blockColumns * p.weightColumn :=
              Nat.mul_le_mul_right _ (by omega)
            exact Nat.lt_of_le_of_lt this hV.yCol_lt
          rw [Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]
          exact Prod.ext rfl (by ring))
        (by simp [Op.SafeAt])
      have ⟨hS10, hS10'⟩ := stepStmt_assign_pair "z_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase p.output)
          (Op.add NumericDType.nat Broadcast.nil.consL.consR
            (Op.mod IntegralDType.nat Broadcast.scalarR
              (Op.mul NumericDType.nat Broadcast.scalarR
                (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "m_offsets"))
                (Op.ref .nat [] "stride_zm")) (Op.constNat 18446744073709551616))
            (Op.mod IntegralDType.nat Broadcast.scalarR
              (Op.mul NumericDType.nat Broadcast.scalarR
                (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "n_offsets"))
                (Op.ref .nat [] "stride_zn")) (Op.constNat 18446744073709551616))))
        s9 m zPtrsV
        (by
          simp [s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8]
          apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul,
            IntegralDType.mod, mOffV, nOffV, Tile.vec, zPtrsV, Broadcast.leftIndex, Broadcast.rightIndex, Nat.zero_add]
          have h1 : (im.val + mb * p.blockRows) * p.outputRow < 18446744073709551616 := by
            have hlt := hmbCoordLt im
            have : (im.val + mb * p.blockRows) * p.outputRow ≤ nM * p.blockRows * p.outputRow :=
              Nat.mul_le_mul_right _ (by omega)
            exact Nat.lt_of_le_of_lt this hV.zRow_lt
          have h2 : (jn.val + nb * p.blockColumns) * p.outputColumn < 18446744073709551616 := by
            have hlt := hnbCoordLt jn
            have : (jn.val + nb * p.blockColumns) * p.outputColumn ≤ nN * p.blockColumns * p.outputColumn :=
              Nat.mul_le_mul_right _ (by omega)
            exact Nat.lt_of_le_of_lt this hV.zCol_lt
          rw [Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]
          exact Prod.ext rfl (by ring))
        (by simp [Op.SafeAt])
      have ⟨hS11, hS11'⟩ := stepStmt_assign_pair "z" (Op.full [p.blockRows, p.blockColumns] (Op.const 0))
        s10 m z0V (by simp [z0V]; rfl) (by simp [Op.SafeAt])
      -- Read-only K-loop (`forRangeDyn`)
      let loopInv (k : Nat) (stL : BlockState) : Prop :=
        stL.regs .nat [] "m_size" = some (Tile.scalar p.rows) ∧
        stL.regs .nat [] "k_size" = some (Tile.scalar p.innerSize) ∧
        stL.regs .nat [] "n_size" = some (Tile.scalar p.columns) ∧
        stL.regs .nat [] "stride_xk" = some (Tile.scalar p.inputInner) ∧
        stL.regs .nat [] "stride_yk" = some (Tile.scalar p.weightInner) ∧
        stL.regs .nat [p.blockRows] "m_offsets" = some mOffV ∧
        stL.regs .nat [p.blockColumns] "n_offsets" = some nOffV ∧
        stL.regs .nat [p.blockInner] "k_offsets" = some kOffV ∧
        stL.regs .ptr [p.blockRows, p.blockInner] "x_ptrs" = some (xPtrsV k) ∧
        stL.regs .ptr [p.blockInner, p.blockColumns] "y_ptrs" = some (yPtrsV k) ∧
        stL.regs .ptr [p.blockRows, p.blockColumns] "z_ptrs" = some zPtrsV ∧
        ∃ vZ, stL.regs .real [p.blockRows, p.blockColumns] "z" = some vZ
      let loopBody : List Stmt :=
        [Stmt.assign .real [p.blockRows, p.blockInner] "x_sub"
          (Op.load .real (MemAccess.ptr (Op.ref .ptr [p.blockRows, p.blockInner] "x_ptrs"))
            (MaskOpt.maskOther
              (Op.boolAnd Broadcast.nil.consL.consR
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "m_offsets"))
                  (Op.ref .nat [] "m_size"))
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockInner]) 0 (Op.ref .nat [p.blockInner] "k_offsets"))
                  (Op.mod IntegralDType.nat Broadcast.nil
                    (Op.sub NumericDType.nat Broadcast.nil
                      (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "k_size") (Op.constNat 18446744073709551616))
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat p.blockInner)))
                    (Op.constNat 18446744073709551616))))
              ((Op.const 0.0).broadcast [p.blockRows, p.blockInner]))),
         Stmt.assign .real [p.blockInner, p.blockColumns] "y_sub"
          (Op.load .real (MemAccess.ptr (Op.ref .ptr [p.blockInner, p.blockColumns] "y_ptrs"))
            (MaskOpt.maskOther
              (Op.boolAnd Broadcast.nil.consL.consR
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockInner]) 1 (Op.ref .nat [p.blockInner] "k_offsets"))
                  (Op.mod IntegralDType.nat Broadcast.nil
                    (Op.sub NumericDType.nat Broadcast.nil
                      (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "k_size") (Op.constNat 18446744073709551616))
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat p.blockInner)))
                    (Op.constNat 18446744073709551616)))
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "n_offsets"))
                  (Op.ref .nat [] "n_size")))
              ((Op.const 0.0).broadcast [p.blockInner, p.blockColumns]))),
         Stmt.assign .real [p.blockRows, p.blockColumns] "z"
          (Op.add NumericDType.real Broadcast.nil.consSame.consSame
            (Op.ref .real [p.blockRows, p.blockColumns] "z")
            ((Op.ref .real [p.blockRows, p.blockInner] "x_sub").dot (batch := [])
              (Op.ref .real [p.blockInner, p.blockColumns] "y_sub") { allowTF32 := some Bool.false })),
         Stmt.assign .ptr [p.blockRows, p.blockInner] "x_ptrs"
          (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [p.blockRows, p.blockInner] "x_ptrs")
            (Op.mod IntegralDType.nat Broadcast.nil
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.ref .nat [] "stride_xk"))
              (Op.constNat 18446744073709551616))),
         Stmt.assign .ptr [p.blockInner, p.blockColumns] "y_ptrs"
          (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [p.blockInner, p.blockColumns] "y_ptrs")
            (Op.mod IntegralDType.nat Broadcast.nil
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.ref .nat [] "stride_yk"))
              (Op.constNat 18446744073709551616)))]
      obtain ⟨sLoop, hLoop, hLoopMem, hLoopInv, hLoopM⟩ :=
        stepForRangeAux_readonly "k" loopBody (readDom p idx) loopInv (cdiv p.innerSize p.blockInner)
          (by
            intro k stL hk ⟨hMR, hKR, hNR, hSykX, hSykY, hmOR, hnOR, hkOR, hxPR, hyPR, hzPR, vZ, hZR⟩
            have hkMulLe : k * p.blockInner ≤ p.innerSize := Nat.le_of_lt (mul_lt_of_lt_cdiv hV.bk_pos hk)
            have hKSub : (p.innerSize + 18446744073709551616 - k * p.blockInner) % 18446744073709551616 =
                p.innerSize - k * p.blockInner := uint64_sub_eq hkMulLe hV.inner_lt
            let t0 := stL.setReg "k" .nat [] (Tile.scalar k)
            let mkXV : Tile .bool [p.blockRows, p.blockInner] := ⟨fun ⟨im, ⟨ik, _⟩⟩ =>
              decide (im.val + mb * p.blockRows < p.rows) && decide (ik.val < p.innerSize - k * p.blockInner)⟩
            let mkYV : Tile .bool [p.blockInner, p.blockColumns] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
              decide (ik.val < p.innerSize - k * p.blockInner) && decide (jn.val + nb * p.blockColumns < p.columns)⟩
            have hEvalMkX : evalOp
                (Op.boolAnd Broadcast.nil.consL.consR
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "m_offsets"))
                    (Op.ref .nat [] "m_size"))
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [p.blockInner]) 0 (Op.ref .nat [p.blockInner] "k_offsets"))
                    (Op.mod IntegralDType.nat Broadcast.nil
                      (Op.sub NumericDType.nat Broadcast.nil
                        (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "k_size") (Op.constNat 18446744073709551616))
                        (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat p.blockInner)))
                      (Op.constNat 18446744073709551616)))) t0 = some mkXV := by
              simp [t0, hMR, hKR, hmOR, hkOR]
              apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
              simp only [Tile.bop, Tile.cop, ComparableDType.lt, NumericDType.add, NumericDType.sub,
                NumericDType.mul, IntegralDType.mod, Tile.scalar, mOffV, kOffV, Tile.vec, mkXV,
                Broadcast.leftIndex, Broadcast.rightIndex, hKSub]
              rfl
            obtain ⟨vX, hLoadX, hLoadXM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [p.blockRows, p.blockInner] "x_ptrs") _
              ((Op.const 0.0).broadcast [p.blockRows, p.blockInner]) .zero (readDom p idx)
              t0 (xPtrsV k) mkXV ⟨fun _ => some (0.0 : ℝ)⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (by simp [t0, hxPR]) hEvalMkX
              (by simp only [evalOp_broadcast_l, evalOp_const, Option.bind_some, Tile.scalar])
              (by
                intro ⟨im, ⟨ik, u⟩⟩ hact; cases u
                simp only [mkXV, Bool.and_eq_true, decide_eq_true_eq] at hact
                have hrow : mb * p.blockRows + im.val < p.rows := by omega
                left; exact ⟨rfl, im, k * p.blockInner + ik.val, hrow, by omega, rfl⟩)
            let t1 := t0.setReg "x_sub" .real [p.blockRows, p.blockInner] vX
            have hEvalMkY : evalOp
                (Op.boolAnd Broadcast.nil.consL.consR
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [p.blockInner]) 1 (Op.ref .nat [p.blockInner] "k_offsets"))
                    (Op.mod IntegralDType.nat Broadcast.nil
                      (Op.sub NumericDType.nat Broadcast.nil
                        (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "k_size") (Op.constNat 18446744073709551616))
                        (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat p.blockInner)))
                      (Op.constNat 18446744073709551616)))
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "n_offsets"))
                    (Op.ref .nat [] "n_size"))) t1 = some mkYV := by
              simp [t1, t0, hKR, hNR, hnOR, hkOR]
              apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
              simp only [Tile.bop, Tile.cop, ComparableDType.lt, NumericDType.add, NumericDType.sub,
                NumericDType.mul, IntegralDType.mod, Tile.scalar, nOffV, kOffV, Tile.vec, mkYV,
                Broadcast.leftIndex, Broadcast.rightIndex, hKSub]
              rfl
            obtain ⟨vY, hLoadY, hLoadYM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [p.blockInner, p.blockColumns] "y_ptrs") _
              ((Op.const 0.0).broadcast [p.blockInner, p.blockColumns]) .zero (readDom p idx)
              t1 (yPtrsV k) mkYV ⟨fun _ => some (0.0 : ℝ)⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (by simp [t1, t0, hyPR]) hEvalMkY
              (by simp only [evalOp_broadcast_l, evalOp_const, Option.bind_some, Tile.scalar])
              (by
                intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
                simp only [mkYV, Bool.and_eq_true, decide_eq_true_eq] at hact
                have hcol : nb * p.blockColumns + jn.val < p.columns := by omega
                right; exact ⟨rfl, jn, k * p.blockInner + ik.val, hcol, by omega, rfl⟩)
            let t2 := t1.setReg "y_sub" .real [p.blockInner, p.blockColumns] vY
            let vZ' : Tile .real [p.blockRows, p.blockColumns] :=
              Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame vZ
                (Tile.dot [] (M := p.blockRows) (K := p.blockInner) (N := p.blockColumns) vX vY)
            have ⟨hB3, hB3M⟩ := stepStmt_assign_forall "z"
              (Op.add NumericDType.real Broadcast.nil.consSame.consSame
                (Op.ref .real [p.blockRows, p.blockColumns] "z")
                ((Op.ref .real [p.blockRows, p.blockInner] "x_sub").dot (batch := [])
                  (Op.ref .real [p.blockInner, p.blockColumns] "y_sub") { allowTF32 := some Bool.false }))
              t2 vZ' (by
                rw [evalOp_add_l]
                have hDot : evalOp ((Op.ref .real [p.blockRows, p.blockInner] "x_sub").dot (batch := [])
                    (Op.ref .real [p.blockInner, p.blockColumns] "y_sub") { allowTF32 := some Bool.false }) t2 =
                    some (Tile.dot [] (M := p.blockRows) (K := p.blockInner) (N := p.blockColumns) vX vY) := by
                  rw [evalOp_dot_2d]; simp [evalOp_ref, t2, t1, BlockState.setReg]
                have hZ2 : evalOp (Op.ref .real [p.blockRows, p.blockColumns] "z") t2 = some vZ := by
                  simp [evalOp_ref, t2, t1, t0, BlockState.setReg, hZR]
                rw [hZ2]; erw [hDot]; rfl)
              (by rw [Op.SafeAt]; refine ⟨by rw [Op.SafeAt]; trivial, ?_⟩; erw [safeAt_dot]; simp [Op.SafeAt])
            let t3 := t2.setReg "z" .real [p.blockRows, p.blockColumns] vZ'
            have ⟨hB4, hB4M⟩ := stepStmt_assign_forall "x_ptrs"
              (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [p.blockRows, p.blockInner] "x_ptrs")
                (Op.mod IntegralDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.ref .nat [] "stride_xk"))
                  (Op.constNat 18446744073709551616))) t3 (xPtrsV (k + 1))
              (by
                simp [t3, t2, t1, t0, hxPR, hSykX]
                apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
                simp only [xPtrsV, Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul,
                  IntegralDType.mod, Broadcast.leftIndex,
                  Nat.mod_eq_of_lt (show p.blockInner * p.inputInner < 18446744073709551616 from hV.xK_lt)]
                exact Prod.ext rfl (by ring))
              (by simp [Op.SafeAt])
            let t4 := t3.setReg "x_ptrs" .ptr [p.blockRows, p.blockInner] (xPtrsV (k + 1))
            have ⟨hB5, hB5M⟩ := stepStmt_assign_forall "y_ptrs"
              (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [p.blockInner, p.blockColumns] "y_ptrs")
                (Op.mod IntegralDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.ref .nat [] "stride_yk"))
                  (Op.constNat 18446744073709551616))) t4 (yPtrsV (k + 1))
              (by
                simp [t4, t3, t2, t1, t0, hyPR, hSykY]
                apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
                simp only [yPtrsV, Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul,
                  IntegralDType.mod, Broadcast.leftIndex,
                  Nat.mod_eq_of_lt (show p.blockInner * p.weightInner < 18446744073709551616 from hV.yK_lt)]
                exact Prod.ext rfl (by ring))
              (by simp [Op.SafeAt])
            let t5 := t4.setReg "y_ptrs" .ptr [p.blockInner, p.blockColumns] (yPtrsV (k + 1))
            refine ⟨t5, ?_, rfl, ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, vZ', ?_⟩, ?_⟩
            · have hB1 := (stepStmt_assign_eq_pair "x_sub" _ t0 t0.mem vX hLoadX hLoadX).1
              have hB2 := (stepStmt_assign_eq_pair "y_sub" _ t1 t1.mem vY hLoadY hLoadY).1
              exact (stepStmts.cons_some hB1).trans <| (stepStmts.cons_some hB2).trans <|
                (stepStmts.cons_some hB3).trans <| (stepStmts.cons_some hB4).trans <|
                (stepStmts.cons_some hB5).trans stepStmts.nil
            · simp [t5, t4, t3, t2, t1, t0, hMR]
            · simp [t5, t4, t3, t2, t1, t0, hKR]
            · simp [t5, t4, t3, t2, t1, t0, hNR]
            · simp [t5, t4, t3, t2, t1, t0, hSykX]
            · simp [t5, t4, t3, t2, t1, t0, hSykY]
            · simp [t5, t4, t3, t2, t1, t0, hmOR]
            · simp [t5, t4, t3, t2, t1, t0, hnOR]
            · simp [t5, t4, t3, t2, t1, t0, hkOR]
            · simp [t5, t4]
            · simp [t5]
            · simp [t5, t4, t3, t2, t1, t0, hzPR]
            · simp [t5, t4, t3]
            · intro m' hAg'
              have hB1' := (stepStmt_assign_eq_pair "x_sub" _ t0 m' vX hLoadX
                (hLoadXM m' (by simpa [t0] using hAg'))).2
              have hB2' := (stepStmt_assign_eq_pair "y_sub" _ t1 m' vY hLoadY
                (hLoadYM m' (by simpa [t1, t0] using hAg'))).2
              change stepStmts loopBody { t0 with mem := m' } = some { t5 with mem := m' }
              exact (stepStmts.cons_some hB1').trans <| (stepStmts.cons_some hB2').trans <|
                (stepStmts.cons_some (hB3M m')).trans <| (stepStmts.cons_some (hB4M m')).trans <|
                (stepStmts.cons_some (hB5M m')).trans stepStmts.nil)
          0 s11 (Nat.zero_le _)
          ⟨by simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4, u3, u2, u1],
           by simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4, u3, u2],
           by simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4, u3],
           by simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5],
           by simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6],
           by simp [s11, s10, s9, s8, s7, s6, s5],
           by simp [s11, s10, s9, s8, s7, s6],
           by simp [s11, s10, s9, s8, s7],
           by simp [s11, s10, s9, s8],
           by simp [s11, s10, s9],
           by simp [s11, s10],
           z0V, by simp [s11]⟩
      rcases hLoopInv with ⟨hML, _, hNL, _, _, hmOL, hnOL, _, _, _, hzPL, vZL, hZL⟩
      let zMaskV : Tile .bool [p.blockRows, p.blockColumns] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        decide (im.val + mb * p.blockRows < p.rows) && decide (jn.val + nb * p.blockColumns < p.columns)⟩
      obtain ⟨F, F', hStore, hStore', hW, _, _, _, _, _, _, _, _, _, hEq⟩ :=
        stepStmt_store_ptr_mask_structural
          (Op.ref .ptr [p.blockRows, p.blockColumns] "z_ptrs")
          (Op.ref .real [p.blockRows, p.blockColumns] "z")
          (Op.boolAnd Broadcast.nil.consL.consR
            (Op.lt ComparableDType.nat Broadcast.scalarR
              (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "m_offsets"))
              (Op.ref .nat [] "m_size"))
            (Op.lt ComparableDType.nat Broadcast.scalarR
              (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "n_offsets"))
              (Op.ref .nat [] "n_size")))
          (own p idx) sLoop m zPtrsV vZL zMaskV
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          (by simp [hzPL]) (by simp [hZL])
          (by
            simp [hmOL, hnOL, hML, hNL]
            apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
            simp only [Tile.bop, Tile.cop, ComparableDType.lt, Tile.scalar, mOffV, nOffV,
              Tile.vec, zMaskV, Broadcast.leftIndex, Broadcast.rightIndex]
            rfl)
          (by
            intro ⟨im, ⟨jn, u⟩⟩ hact; cases u
            simp only [zMaskV, Bool.and_eq_true, decide_eq_true_eq] at hact
            have hrow : mb * p.blockRows + im.val < p.rows := by omega
            have hcol : nb * p.blockColumns + jn.val < p.columns := by omega
            exact ⟨rfl, im, jn, hrow, hcol, rfl⟩)
          (by
            intro r o ⟨hr, im, jn, hm, hn, ho⟩
            change mb * p.blockRows + im.val < p.rows at hm
            change nb * p.blockColumns + jn.val < p.columns at hn
            refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, ?_, ?_⟩
            · simp only [zMaskV, show im.val + mb * p.blockRows < p.rows by omega,
                show jn.val + nb * p.blockColumns < p.columns by omega, decide_true, Bool.and_self]
            · exact Prod.ext hr.symm ho.symm)
      have hKStop : ∀ (stK : BlockState),
          stK.regs .nat [] "k_size" = some (Tile.scalar p.innerSize) →
          evalOp (Op.div NumericDType.nat Broadcast.nil
            (Op.sub NumericDType.nat Broadcast.nil
              (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "k_size") (Op.constNat p.blockInner))
              (Op.constNat 1))
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.constNat 0)).natRequire
              (Op.constNat p.blockInner))) stK = some (Tile.scalar (cdiv p.innerSize p.blockInner)) := by
        intro stK hK
        have hreq := evalOp_natRequire_ne_zero (Op.constNat p.blockInner) stK p.blockInner (by simp) hV.bk_pos
        simp only [evalOp_div, evalOp_sub, evalOp_add, evalOp_constNat, evalOp_ref, hK, hreq]
        rfl
      have hK11 : s11.regs .nat [] "k_size" = some (Tile.scalar p.innerSize) := by
        simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4, u3, u2]
      have hLoopStep : stepStmt (Stmt.forRangeDyn "k" (Op.constNat 0)
          (Op.div NumericDType.nat Broadcast.nil
            (Op.sub NumericDType.nat Broadcast.nil
              (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "k_size") (Op.constNat p.blockInner))
              (Op.constNat 1))
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.constNat 0)).natRequire
              (Op.constNat p.blockInner)))
          (Op.constNat 1) loopBody) s11 = some sLoop := by
        rw [stepStmt]; simp only [evalOp_constNat, hKStop s11 hK11]; exact hLoop
      have hLoopStep' : stepStmt (Stmt.forRangeDyn "k" (Op.constNat 0)
          (Op.div NumericDType.nat Broadcast.nil
            (Op.sub NumericDType.nat Broadcast.nil
              (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "k_size") (Op.constNat p.blockInner))
              (Op.constNat 1))
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.constNat 0)).natRequire
              (Op.constNat p.blockInner)))
          (Op.constNat 1) loopBody) { s11 with mem := m } = some { sLoop with mem := m } := by
        rw [stepStmt]; simp only [evalOp_constNat, hKStop { s11 with mem := m } hK11]
        exact hLoopM m (by simpa [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
          u9, u8, u7, u6, u5, u4, u3, u2, u1, a9, a8, a7, a6, a5, a4, a3, a2, a1] using hAgree)
      refine ⟨F, F', ?_, ?_, ?_, hEq⟩
      · rw [stepStmts.cons_some hA1, stepStmts.cons_some hA2, stepStmts.cons_some hA3,
            stepStmts.cons_some hA4, stepStmts.cons_some hA5, stepStmts.cons_some hA6,
            stepStmts.cons_some hA7, stepStmts.cons_some hA8, stepStmts.cons_some hA9,
            stepStmts.cons_some hU1, stepStmts.cons_some hU2, stepStmts.cons_some hU3,
            stepStmts.cons_some hU4, stepStmts.cons_some hU5, stepStmts.cons_some hU6,
            stepStmts.cons_some hU7, stepStmts.cons_some hU8, stepStmts.cons_some hU9,
            stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
            stepStmts.cons_some hS4, stepStmts.cons_some hS5, stepStmts.cons_some hS6,
            stepStmts.cons_some hS7]
        erw [stepStmts.cons_some hS8, stepStmts.cons_some hS9, stepStmts.cons_some hS10]
        rw [stepStmts.cons_some hS11]
        erw [stepStmts.cons_some hLoopStep, stepStmts.cons_some hStore]
        exact stepStmts.nil
      · rw [stepStmts.cons_some hA1', stepStmts.cons_some hA2', stepStmts.cons_some hA3',
            stepStmts.cons_some hA4', stepStmts.cons_some hA5', stepStmts.cons_some hA6',
            stepStmts.cons_some hA7', stepStmts.cons_some hA8', stepStmts.cons_some hA9',
            stepStmts.cons_some hU1', stepStmts.cons_some hU2', stepStmts.cons_some hU3',
            stepStmts.cons_some hU4', stepStmts.cons_some hU5', stepStmts.cons_some hU6',
            stepStmts.cons_some hU7', stepStmts.cons_some hU8', stepStmts.cons_some hU9',
            stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
            stepStmts.cons_some hS4', stepStmts.cons_some hS5', stepStmts.cons_some hS6',
            stepStmts.cons_some hS7']
        erw [stepStmts.cons_some hS8', stepStmts.cons_some hS9', stepStmts.cons_some hS10']
        rw [stepStmts.cons_some hS11']
        erw [stepStmts.cons_some hLoopStep', stepStmts.cons_some hStore']
        exact stepStmts.nil
      · intro r o hnot
        have h1 := hW r o hnot
        have h2 : sLoop.mem r o = st0.mem r o := by
          simp only [hLoopMem, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
            u9, u8, u7, u6, u5, u4, u3, u2, u1, a9, a8, a7, a6, a5, a4, a3, a2, a1, BlockState.setReg]
        exact h2.symm.trans h1
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne ⟨r, o⟩
      ⟨_, im₁, jn₁, hm₁, hn₁, ho₁⟩ ⟨_, im₂, jn₂, hm₂, hn₂, ho₂⟩
    dsimp only at hm₁ hn₁ ho₁ hm₂ hn₂ ho₂
    have hrc := hLayout _ _ _ _ hm₁ hn₁ hm₂ hn₂ (ho₁.symm.trans ho₂)
    have hmb := (block_coord_inj im₁.isLt im₂.isLt hrc.1).1
    have hnb := (block_coord_inj jn₁.isLt jn₂.isLt hrc.2).1
    have hpid : idx₁.toPids 0 = idx₂.toPids 0 := by
      have h1 := Nat.div_add_mod (idx₁.toPids 0) (cdiv p.columns p.blockColumns)
      have h2 := Nat.div_add_mod (idx₂.toPids 0) (cdiv p.columns p.blockColumns)
      rw [hmb, hnb] at h1; omega
    exact hne (grid1_ext hpid)

end Row2MatmulTriton1

/-! ## Section 7: Row 3 — `matmul_triton2` -/

namespace Row3MatmulTriton2

open VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly
open VeriTile.Bench.Repairs.MatmulTriton2.Revision001

/-- 64-bit unsigned no-wrap bounds for `matmul_triton2`'s `tl.uint64` arithmetic. -/
structure ValidU64 (p : Core.Parameters) : Prop where
  rows_pos : 0 < p.rows
  cols_pos : 0 < p.columns
  bm_pos : 0 < p.blockRows
  bk_pos : 0 < p.blockInner
  bn_pos : 0 < p.blockColumns
  gm_pos : 0 < p.groupRows
  rows_lt : p.rows < 2 ^ 64
  inner_lt : p.innerSize < 2 ^ 64
  cols_lt : p.columns < 2 ^ 64
  inRow_lt : p.inputRow < 2 ^ 64
  inInner_lt : p.inputInner < 2 ^ 64
  wtInner_lt : p.weightInner < 2 ^ 64
  wtCol_lt : p.weightColumn < 2 ^ 64
  outRow_lt : p.outputRow < 2 ^ 64
  outCol_lt : p.outputColumn < 2 ^ 64
  bm_lt : p.blockRows < 2 ^ 64
  bk_lt : p.blockInner < 2 ^ 64
  bn_lt : p.blockColumns < 2 ^ 64
  gm_lt : p.groupRows < 2 ^ 64
  grid_lt : cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns < 2 ^ 64
  aOff_lt : cdiv p.rows p.blockRows * p.blockRows * p.inputRow + p.blockInner * p.inputInner < 2 ^ 64
  bOff_lt : p.blockInner * p.weightInner + cdiv p.columns p.blockColumns * p.blockColumns * p.weightColumn < 2 ^ 64
  cOff_lt : cdiv p.rows p.blockRows * p.blockRows * p.outputRow + cdiv p.columns p.blockColumns * p.blockColumns * p.outputColumn < 2 ^ 64

/-- Per-program owned output footprint for `matmul_triton2`: active in-bounds
`[blockRows, blockColumns]` tile of `p.output` at grouped swizzled coordinates
`(swizzleM1, swizzleN)`. -/
def own (p : Core.Parameters)
    (idx : GridIndex ⟨[cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns]⟩) : WriteFootprint :=
  let pid := idx.toPids 0
  let pm := swizzleM1 (cdiv p.rows p.blockRows) (cdiv p.columns p.blockColumns) p.groupRows pid
  let pn := swizzleN (cdiv p.rows p.blockRows) (cdiv p.columns p.blockColumns) p.groupRows pid
  fun a =>
    a.1 = p.output ∧
    ∃ im : Fin p.blockRows, ∃ jn : Fin p.blockColumns,
      pm * p.blockRows + im.val < p.rows ∧
      pn * p.blockColumns + jn.val < p.columns ∧
      a.2 = (pm * p.blockRows + im.val) * p.outputRow +
            (pn * p.blockColumns + jn.val) * p.outputColumn

/-- Tight per-program read domain for `matmul_triton2`: strictly the active in-bounds rows
`[pm * blockRows, (pm+1) * blockRows)` of `p.input` and columns `[pn * blockColumns, (pn+1) * blockColumns)`
of `p.weight` across `k < p.innerSize`. -/
def readDom (p : Core.Parameters)
    (idx : GridIndex ⟨[cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns]⟩) : WriteFootprint :=
  let pid := idx.toPids 0
  let pm := swizzleM1 (cdiv p.rows p.blockRows) (cdiv p.columns p.blockColumns) p.groupRows pid
  let pn := swizzleN (cdiv p.rows p.blockRows) (cdiv p.columns p.blockColumns) p.groupRows pid
  fun a =>
    (a.1 = p.input ∧
      ∃ im : Fin p.blockRows, ∃ k : Nat,
        pm * p.blockRows + im.val < p.rows ∧ k < p.innerSize ∧
        a.2 = (pm * p.blockRows + im.val) * p.inputRow + k * p.inputInner) ∨
    (a.1 = p.weight ∧
      ∃ jn : Fin p.blockColumns, ∃ k : Nat,
        pn * p.blockColumns + jn.val < p.columns ∧ k < p.innerSize ∧
        a.2 = k * p.weightInner + (pn * p.blockColumns + jn.val) * p.weightColumn)

/-- `matmul_triton2`'s quoted `KernelOnly.source` projects cleanly through `toAlgorithm?`. -/
theorem matmul_triton2_toAlgorithm_ok (p : Core.Parameters) :
    let ck := source p
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  simp [source, bodyKernel, arguments, ComputeKernel.withScalarArguments, ComputeKernel.surfaceBody,
    ScalarArgument.statement, ScalarArgument.integer,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind, List.map]

/-- In-bounds write footprint for `matmul_triton2`: every active write targets `p.output`
strictly below `stride2DExtent p.rows p.columns p.outputRow p.outputColumn`. -/
theorem matmul_triton2_foot_inBounds (p : Core.Parameters)
    (hStrides : Valid2DStrides p.rows p.columns p.outputRow p.outputColumn) :
    ∀ idx r o, own p idx (r, o) →
      r = p.output ∧ o < stride2DExtent p.rows p.columns p.outputRow p.outputColumn := by
  intro idx r o ⟨hr, _, _, hm, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho]; exact hStrides.offset_lt hm hn⟩

/-- Full structural opaque-FP contract for `matmul_triton2` directly on
`MatmulTriton2.KernelOnly.source.toAlgKernel`. -/

theorem matmul_triton2_structural (p : Core.Parameters) (hV : ValidU64 p)
    (hStrides : Valid2DStrides p.rows p.columns p.outputRow p.outputColumn)
    (s : BlockState) :
    GridStructural (source p).toAlgKernel
      ⟨[cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns]⟩
      (own p) (readDom p) s ∧
    (∀ idx r o, own p idx (r, o) →
      r = p.output ∧ o < stride2DExtent p.rows p.columns p.outputRow p.outputColumn) := by
  refine ⟨?_, matmul_triton2_foot_inBounds p hStrides⟩
  have hLayout : Layout2DInjective p.rows p.columns p.outputRow p.outputColumn := hStrides.toLayout
  have hNN : 0 < cdiv p.columns p.blockColumns := cdiv_pos hV.cols_pos hV.bn_pos
  have hNM : 0 < cdiv p.rows p.blockRows := cdiv_pos hV.rows_pos hV.bm_pos
  apply GridStructural.ofProgram
  · intro st idx _ _
    set st0 := st.withGridIndex idx
    set pid := idx.toPids 0
    have hpidLt : pid < cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns := grid1_pid0_lt idx
    have hst0_p0 : st0.pids 0 = pid :=
      BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_one⟩
    let nM := cdiv p.rows p.blockRows
    let nN := cdiv p.columns p.blockColumns
    let npg := p.groupRows * nN
    let gid := pid / npg
    let fpm := gid * p.groupRows
    let gsm := min (nM - fpm) p.groupRows
    let pm := swizzleM1 nM nN p.groupRows pid
    let pn := swizzleN nM nN p.groupRows pid
    obtain ⟨hnpgPos, hfpmLt, hgsmPos, hremLt⟩ := swizzle_group_bounds hNN hV.gm_pos hpidLt
    have hfpmLe : fpm ≤ nM := Nat.le_of_lt hfpmLt
    have hnMLt64 : nM < 2 ^ 64 := by
      have : nM ≤ nM * nN := Nat.le_mul_of_pos_right nM hNN
      exact Nat.lt_of_le_of_lt this hV.grid_lt
    have hpmLt : pm < nM := by
      have hm : pid % gsm < gsm := Nat.mod_lt pid hgsmPos
      have hmin : gsm ≤ nM - fpm := Nat.min_le_left _ _
      show fpm + pid % gsm < nM; omega
    have hpnLt : pn < nN := by
      show (pid % npg) / gsm < nN
      exact Nat.div_lt_of_lt_mul hremLt
    have hpmCoordLt : ∀ im : Fin p.blockRows, pm * p.blockRows + im.val < nM * p.blockRows := by
      intro im
      have h1 : (pm + 1) * p.blockRows ≤ nM * p.blockRows := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hpmLt)
      rw [Nat.succ_mul] at h1; omega
    have hpnCoordLt : ∀ jn : Fin p.blockColumns, pn * p.blockColumns + jn.val < nN * p.blockColumns := by
      intro jn
      have h1 : (pn + 1) * p.blockColumns ≤ nN * p.blockColumns := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hpnLt)
      rw [Nat.succ_mul] at h1; omega
    let ck := source p
    change ProgramStructural ck.toAlgKernel (own p idx) (readDom p idx) st0
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom p idx (r, o) → m r o = st0.mem r o) →
        ∃ F F', exec ck.toAlgKernel st0 = some F ∧
          exec ck.toAlgKernel { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own p idx) st0 F ∧
          ∀ r o, own p idx (r, o) → F'.mem r o = F.mem r o := by
      intro m hAgree
      unfold exec ck source bodyKernel arguments
      simp only [ComputeKernel.withScalarArguments, ComputeKernel.surfaceBody,
        ScalarArgument.statement, ScalarArgument.integer,
        ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        ComputeDType.eraseDType, Except.bind, bind, List.map, List.cons_append, List.nil_append]
      -- 9 scalar argument binds (Int)
      let a1 := st0.setReg "M" .int [] (Tile.scalar (p.rows : Int))
      let a2 := a1.setReg "N" .int [] (Tile.scalar (p.columns : Int))
      let a3 := a2.setReg "K" .int [] (Tile.scalar (p.innerSize : Int))
      let a4 := a3.setReg "stride_am" .int [] (Tile.scalar (p.inputRow : Int))
      let a5 := a4.setReg "stride_ak" .int [] (Tile.scalar (p.inputInner : Int))
      let a6 := a5.setReg "stride_bk" .int [] (Tile.scalar (p.weightInner : Int))
      let a7 := a6.setReg "stride_bn" .int [] (Tile.scalar (p.weightColumn : Int))
      let a8 := a7.setReg "stride_cm" .int [] (Tile.scalar (p.outputRow : Int))
      let a9 := a8.setReg "stride_cn" .int [] (Tile.scalar (p.outputColumn : Int))
      have ⟨hA1, hA1'⟩ := stepStmt_assign_pair "M" (Op.constInt (p.rows : Int)) st0 m (Tile.scalar (p.rows : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA2, hA2'⟩ := stepStmt_assign_pair "N" (Op.constInt (p.columns : Int)) a1 m (Tile.scalar (p.columns : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA3, hA3'⟩ := stepStmt_assign_pair "K" (Op.constInt (p.innerSize : Int)) a2 m (Tile.scalar (p.innerSize : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA4, hA4'⟩ := stepStmt_assign_pair "stride_am" (Op.constInt (p.inputRow : Int)) a3 m (Tile.scalar (p.inputRow : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA5, hA5'⟩ := stepStmt_assign_pair "stride_ak" (Op.constInt (p.inputInner : Int)) a4 m (Tile.scalar (p.inputInner : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA6, hA6'⟩ := stepStmt_assign_pair "stride_bk" (Op.constInt (p.weightInner : Int)) a5 m (Tile.scalar (p.weightInner : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA7, hA7'⟩ := stepStmt_assign_pair "stride_bn" (Op.constInt (p.weightColumn : Int)) a6 m (Tile.scalar (p.weightColumn : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA8, hA8'⟩ := stepStmt_assign_pair "stride_cm" (Op.constInt (p.outputRow : Int)) a7 m (Tile.scalar (p.outputRow : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      have ⟨hA9, hA9'⟩ := stepStmt_assign_pair "stride_cn" (Op.constInt (p.outputColumn : Int)) a8 m (Tile.scalar (p.outputColumn : Int)) (evalOp_constInt_l _ _) (by simp [Op.SafeAt])
      -- 9 uint64 casts
      let u1 := a9.setReg "M" .nat [] (Tile.scalar p.rows)
      let u2 := u1.setReg "N" .nat [] (Tile.scalar p.columns)
      let u3 := u2.setReg "K" .nat [] (Tile.scalar p.innerSize)
      let u4 := u3.setReg "stride_am" .nat [] (Tile.scalar p.inputRow)
      let u5 := u4.setReg "stride_ak" .nat [] (Tile.scalar p.inputInner)
      let u6 := u5.setReg "stride_bk" .nat [] (Tile.scalar p.weightInner)
      let u7 := u6.setReg "stride_bn" .nat [] (Tile.scalar p.weightColumn)
      let u8 := u7.setReg "stride_cm" .nat [] (Tile.scalar p.outputRow)
      let u9 := u8.setReg "stride_cn" .nat [] (Tile.scalar p.outputColumn)
      have ⟨hU1, hU1'⟩ := stepStmt_assign_pair "M" (Op.intToUnsigned 64 (Op.ref .int [] "M")) a9 m (Tile.scalar p.rows)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "M") a9 (Tile.scalar (Int.ofNat p.rows)) (by simp [a9, a8, a7, a6, a5, a4, a3, a2, a1]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.rows_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU2, hU2'⟩ := stepStmt_assign_pair "N" (Op.intToUnsigned 64 (Op.ref .int [] "N")) u1 m (Tile.scalar p.columns)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "N") u1 (Tile.scalar (Int.ofNat p.columns)) (by simp [u1, a9, a8, a7, a6, a5, a4, a3, a2]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.cols_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU3, hU3'⟩ := stepStmt_assign_pair "K" (Op.intToUnsigned 64 (Op.ref .int [] "K")) u2 m (Tile.scalar p.innerSize)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "K") u2 (Tile.scalar (Int.ofNat p.innerSize)) (by simp [u2, u1, a9, a8, a7, a6, a5, a4, a3]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.inner_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU4, hU4'⟩ := stepStmt_assign_pair "stride_am" (Op.intToUnsigned 64 (Op.ref .int [] "stride_am")) u3 m (Tile.scalar p.inputRow)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_am") u3 (Tile.scalar (Int.ofNat p.inputRow)) (by simp [u3, u2, u1, a9, a8, a7, a6, a5, a4]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.inRow_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU5, hU5'⟩ := stepStmt_assign_pair "stride_ak" (Op.intToUnsigned 64 (Op.ref .int [] "stride_ak")) u4 m (Tile.scalar p.inputInner)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_ak") u4 (Tile.scalar (Int.ofNat p.inputInner)) (by simp [u4, u3, u2, u1, a9, a8, a7, a6, a5]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.inInner_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU6, hU6'⟩ := stepStmt_assign_pair "stride_bk" (Op.intToUnsigned 64 (Op.ref .int [] "stride_bk")) u5 m (Tile.scalar p.weightInner)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_bk") u5 (Tile.scalar (Int.ofNat p.weightInner)) (by simp [u5, u4, u3, u2, u1, a9, a8, a7, a6]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.wtInner_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU7, hU7'⟩ := stepStmt_assign_pair "stride_bn" (Op.intToUnsigned 64 (Op.ref .int [] "stride_bn")) u6 m (Tile.scalar p.weightColumn)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_bn") u6 (Tile.scalar (Int.ofNat p.weightColumn)) (by simp [u6, u5, u4, u3, u2, u1, a9, a8, a7]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.wtCol_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU8, hU8'⟩ := stepStmt_assign_pair "stride_cm" (Op.intToUnsigned 64 (Op.ref .int [] "stride_cm")) u7 m (Tile.scalar p.outputRow)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_cm") u7 (Tile.scalar (Int.ofNat p.outputRow)) (by simp [u7, u6, u5, u4, u3, u2, u1, a9, a8]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.outRow_lt⟩)) (by simp [Op.SafeAt])
      have ⟨hU9, hU9'⟩ := stepStmt_assign_pair "stride_cn" (Op.intToUnsigned 64 (Op.ref .int [] "stride_cn")) u8 m (Tile.scalar p.outputColumn)
        (evalOp_intToUnsigned_64_of_lt (Op.ref .int [] "stride_cn") u8 (Tile.scalar (Int.ofNat p.outputColumn)) (by simp [u8, u7, u6, u5, u4, u3, u2, u1, a9]) (fun _ => ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hV.outCol_lt⟩)) (by simp [Op.SafeAt])
      -- Swizzle1 preamble
      let s1 := u9.setReg "pid" .nat [] (Tile.scalar pid)
      let s2 := s1.setReg "num_pid_m" .nat [] (Tile.scalar nM)
      let s3 := s2.setReg "num_pid_n" .nat [] (Tile.scalar nN)
      let s4 := s3.setReg "num_pid_in_group" .nat [] (Tile.scalar npg)
      let s5 := s4.setReg "group_id" .nat [] (Tile.scalar gid)
      let s6 := s5.setReg "first_pid_m" .nat [] (Tile.scalar fpm)
      let s7 := s6.setReg "group_size_m" .nat [] (Tile.scalar gsm)
      let s8 := s7.setReg "pid_m" .nat [] (Tile.scalar pm)
      let s9 := s8.setReg "pid_n" .nat [] (Tile.scalar pn)
      let offAmV : Tile .nat [p.blockRows] := Tile.vec fun i => pm * p.blockRows + i.val
      let offBnV : Tile .nat [p.blockColumns] := Tile.vec fun j => pn * p.blockColumns + j.val
      let offKV : Tile .nat [p.blockInner] := Tile.vec fun k => k.val
      let s10 := s9.setReg "offs_am" .nat [p.blockRows] offAmV
      let s11 := s10.setReg "offs_bn" .nat [p.blockColumns] offBnV
      let s12 := s11.setReg "offs_k" .nat [p.blockInner] offKV
      let aPtrsV (k : Nat) : Tile .ptr [p.blockRows, p.blockInner] := ⟨fun ⟨im, ⟨ik, _⟩⟩ =>
        (p.input, (pm * p.blockRows + im.val) * p.inputRow + (k * p.blockInner + ik.val) * p.inputInner)⟩
      let bPtrsV (k : Nat) : Tile .ptr [p.blockInner, p.blockColumns] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
        (p.weight, (k * p.blockInner + ik.val) * p.weightInner + (pn * p.blockColumns + jn.val) * p.weightColumn)⟩
      let s13 := s12.setReg "a_ptrs" .ptr [p.blockRows, p.blockInner] (aPtrsV 0)
      let s14 := s13.setReg "b_ptrs" .ptr [p.blockInner, p.blockColumns] (bPtrsV 0)
      let acc0V : Tile .real [p.blockRows, p.blockColumns] := ⟨fun _ => (0 : WithBot ℝ)⟩
      let s15 := s14.setReg "accumulator" .real [p.blockRows, p.blockColumns] acc0V
      have ⟨hS1, hS1'⟩ := stepStmt_assign_pair "pid" (Op.natToUnsigned 64 (Op.programId 0)) u9 m (Tile.scalar pid)
        (evalOp_natToUnsigned_64_of_lt _ u9 (Tile.scalar pid)
          (by simp only [evalOp_programId, u9, u8, u7, u6, u5, u4, u3, u2, u1, a9, a8, a7, a6, a5, a4, a3, a2, a1, BlockState.setReg, hst0_p0])
          (fun _ => Nat.lt_trans hpidLt hV.grid_lt)) (by simp [Op.SafeAt])
      have ⟨hS2, hS2'⟩ := stepStmt_assign_pair "num_pid_m"
        (Op.div NumericDType.nat Broadcast.nil
          (Op.sub NumericDType.nat Broadcast.nil
            (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "M") (Op.constNat p.blockRows)) (Op.constNat 1))
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat p.blockRows) (Op.constNat 0)).natRequire (Op.constNat p.blockRows)))
        s1 m (Tile.scalar nM)
        (by
          have hreq := evalOp_natRequire_ne_zero (Op.constNat p.blockRows) s1 p.blockRows (by simp) hV.bm_pos
          simp only [evalOp_div, evalOp_sub, evalOp_add, evalOp_constNat, evalOp_ref, s1, u9, u8, u7, u6, u5, u4, u3, u2, u1,
            hreq]; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS3, hS3'⟩ := stepStmt_assign_pair "num_pid_n"
        (Op.div NumericDType.nat Broadcast.nil
          (Op.sub NumericDType.nat Broadcast.nil
            (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "N") (Op.constNat p.blockColumns)) (Op.constNat 1))
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat p.blockColumns) (Op.constNat 0)).natRequire (Op.constNat p.blockColumns)))
        s2 m (Tile.scalar nN)
        (by
          have hreq := evalOp_natRequire_ne_zero (Op.constNat p.blockColumns) s2 p.blockColumns (by simp) hV.bn_pos
          simp only [evalOp_div, evalOp_sub, evalOp_add, evalOp_constNat, evalOp_ref, s2, s1, u9, u8, u7, u6, u5, u4, u3, u2,
            hreq]; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS4, hS4'⟩ := stepStmt_assign_pair "num_pid_in_group"
        (Op.mul NumericDType.nat Broadcast.nil (Op.constNat p.groupRows) (Op.ref .nat [] "num_pid_n"))
        s3 m (Tile.scalar npg) (by simp [s3, npg]; rfl) (by simp [Op.SafeAt])
      have ⟨hS5, hS5'⟩ := stepStmt_assign_pair "group_id"
        (Op.floorDiv IntegralDType.nat Broadcast.nil (Op.ref .nat [] "pid")
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_in_group") (Op.constNat 0)).natRequire
            (Op.ref .nat [] "num_pid_in_group")))
        s4 m (Tile.scalar gid)
        (by
          have hreq := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_pid_in_group") s4 npg (by simp [s4]) hnpgPos
          simp only [evalOp_floorDiv_l, evalOp_ref, s4, s3, s2, s1, 
            hreq, Option.bind_some]; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "first_pid_m"
        (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "group_id") (Op.constNat p.groupRows))
        s5 m (Tile.scalar fpm) (by simp [s5, fpm]; rfl) (by simp [Op.SafeAt])
      have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "group_size_m"
        (Op.natToUnsigned 64
          ((Op.lt ComparableDType.nat Broadcast.nil
              (Op.mod IntegralDType.nat Broadcast.nil
                (Op.sub NumericDType.nat Broadcast.nil
                  (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_m") (Op.constNat 18446744073709551616))
                  (Op.ref .nat [] "first_pid_m")) (Op.constNat 18446744073709551616))
              (Op.constNat p.groupRows)).where
            (Op.mod IntegralDType.nat Broadcast.nil
              (Op.sub NumericDType.nat Broadcast.nil
                (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_m") (Op.constNat 18446744073709551616))
                (Op.ref .nat [] "first_pid_m")) (Op.constNat 18446744073709551616))
            (Op.constNat p.groupRows)))
        s6 m (Tile.scalar gsm)
        (evalOp_natToUnsigned_64_of_lt _ s6 (Tile.scalar gsm)
          (by
            have hsub := uint64_sub_eq hfpmLe hnMLt64
            simp only [evalOp_where_l, evalOp_lt_l, evalOp_mod_l, evalOp_sub, evalOp_add, evalOp_constNat,
              evalOp_ref, s6, s5, s4, s3, s2, BlockState.setReg_same, 
              Option.bind_some]
            apply congrArg some; apply Tile.ext; intro u; cases u
            simp only [Tile.select, Tile.cop, Tile.bop, ComparableDType.lt, NumericDType.add,
              NumericDType.sub, IntegralDType.mod, Tile.scalar, castTile, Broadcast.leftIndex,
              Broadcast.rightIndex, hsub, gsm, Nat.min_def]
            by_cases hlt : nM - fpm < p.groupRows
            · simp [hlt, Nat.le_of_lt hlt]
            · by_cases heq : nM - fpm = p.groupRows
              · simp [heq]
              · simp [hlt, show ¬ (nM - fpm ≤ p.groupRows) by omega])
          (fun _ => Nat.lt_of_le_of_lt (Nat.min_le_right _ _) hV.gm_lt))
        (by simp [Op.SafeAt])
      have ⟨hS8, hS8'⟩ := stepStmt_assign_pair "pid_m"
        (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "first_pid_m")
          (Op.mod IntegralDType.nat Broadcast.nil (Op.ref .nat [] "pid")
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "group_size_m") (Op.constNat 0)).natRequire
              (Op.ref .nat [] "group_size_m"))))
        s7 m (Tile.scalar pm)
        (by
          have hr2 := evalOp_natRequire_ne_zero (Op.ref .nat [] "group_size_m") s7 gsm (by simp [s7]) hgsmPos
          simp only [evalOp_add, evalOp_mod_l, evalOp_ref, s7, s6, s5, s4, s3, s2, s1,
            
            hr2, Option.bind_some]; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS9, hS9'⟩ := stepStmt_assign_pair "pid_n"
        (Op.floorDiv IntegralDType.nat Broadcast.nil
          (Op.mod IntegralDType.nat Broadcast.nil (Op.ref .nat [] "pid")
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "num_pid_in_group") (Op.constNat 0)).natRequire
              (Op.ref .nat [] "num_pid_in_group")))
          ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref .nat [] "group_size_m") (Op.constNat 0)).natRequire
            (Op.ref .nat [] "group_size_m")))
        s8 m (Tile.scalar pn)
        (by
          have hr1 := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_pid_in_group") s8 npg (by simp [s8, s7, s6, s5, s4]) hnpgPos
          have hr2 := evalOp_natRequire_ne_zero (Op.ref .nat [] "group_size_m") s8 gsm (by simp [s8, s7]) hgsmPos
          simp only [evalOp_floorDiv_l, evalOp_mod_l, evalOp_ref, s8, s7, s6, s5, s4, s3, s2, s1,
            
            hr1, hr2, Option.bind_some]; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS10, hS10'⟩ := stepStmt_assign_pair "offs_am"
        (Op.add NumericDType.nat Broadcast.scalarL
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_m") (Op.constNat p.blockRows))
          (Op.natToUnsigned 64 (Op.arange p.blockRows))) s9 m offAmV
        (by
          have har := evalOp_natToUnsigned_64_of_lt (Op.arange p.blockRows) s9 (Tile.vec fun i => i.val)
            (by simp) (fun ⟨i, _⟩ => Nat.lt_trans i.isLt hV.bm_lt)
          rw [evalOp_add]; simp [s9, s8, har]; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS11, hS11'⟩ := stepStmt_assign_pair "offs_bn"
        (Op.add NumericDType.nat Broadcast.scalarL
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "pid_n") (Op.constNat p.blockColumns))
          (Op.natToUnsigned 64 (Op.arange p.blockColumns))) s10 m offBnV
        (by
          have har := evalOp_natToUnsigned_64_of_lt (Op.arange p.blockColumns) s10 (Tile.vec fun j => j.val)
            (by simp) (fun ⟨j, _⟩ => Nat.lt_trans j.isLt hV.bn_lt)
          rw [evalOp_add]; simp [s10, s9, har]; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl)
        (by simp [Op.SafeAt])
      have ⟨hS12, hS12'⟩ := stepStmt_assign_pair "offs_k" (Op.natToUnsigned 64 (Op.arange p.blockInner))
        s11 m offKV
        (evalOp_natToUnsigned_64_of_lt (Op.arange p.blockInner) s11 offKV (by simp [offKV])
          (fun ⟨ik, _⟩ => Nat.lt_trans ik.isLt hV.bk_lt))
        (by simp [Op.SafeAt])
      have hAKLt : p.blockInner * p.inputInner < 2 ^ 64 := Nat.lt_of_le_of_lt (Nat.le_add_left _ _) hV.aOff_lt
      have hBKLt : p.blockInner * p.weightInner < 2 ^ 64 := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hV.bOff_lt
      have ⟨hS13, hS13'⟩ := stepStmt_assign_pair "a_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase p.input)
          (Op.mod IntegralDType.nat Broadcast.scalarR
            (Op.add NumericDType.nat Broadcast.nil.consL.consR
              (Op.mod IntegralDType.nat Broadcast.scalarR
                (Op.mul NumericDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "offs_am"))
                  (Op.ref .nat [] "stride_am")) (Op.constNat 18446744073709551616))
              (Op.mod IntegralDType.nat Broadcast.scalarR
                (Op.mul NumericDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockInner]) 0 (Op.ref .nat [p.blockInner] "offs_k"))
                  (Op.ref .nat [] "stride_ak")) (Op.constNat 18446744073709551616)))
            (Op.constNat 18446744073709551616)))
        s12 m (aPtrsV 0)
        (by
          simp [s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4]
          apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul,
            IntegralDType.mod, offAmV, offKV, Tile.vec, aPtrsV, Broadcast.leftIndex, Broadcast.rightIndex, Nat.zero_add, Nat.zero_mul]
          have h1 : (pm * p.blockRows + im.val) * p.inputRow ≤ nM * p.blockRows * p.inputRow :=
            Nat.mul_le_mul_right _ (Nat.le_of_lt (hpmCoordLt im))
          have h2 : ik.val * p.inputInner ≤ p.blockInner * p.inputInner :=
            Nat.mul_le_mul_right _ (Nat.le_of_lt ik.isLt)
          have hSum : (pm * p.blockRows + im.val) * p.inputRow + ik.val * p.inputInner < 18446744073709551616 :=
            Nat.lt_of_le_of_lt (Nat.add_le_add h1 h2) hV.aOff_lt
          simp only [Nat.mod_eq_of_lt (show (pm * p.blockRows + im.val) * p.inputRow < 18446744073709551616 by omega),
            Nat.mod_eq_of_lt (show ik.val * p.inputInner < 18446744073709551616 by omega),
            Nat.mod_eq_of_lt hSum])
        (by simp [Op.SafeAt])
      have ⟨hS14, hS14'⟩ := stepStmt_assign_pair "b_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase p.weight)
          (Op.mod IntegralDType.nat Broadcast.scalarR
            (Op.add NumericDType.nat Broadcast.nil.consL.consR
              (Op.mod IntegralDType.nat Broadcast.scalarR
                (Op.mul NumericDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockInner]) 1 (Op.ref .nat [p.blockInner] "offs_k"))
                  (Op.ref .nat [] "stride_bk")) (Op.constNat 18446744073709551616))
              (Op.mod IntegralDType.nat Broadcast.scalarR
                (Op.mul NumericDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "offs_bn"))
                  (Op.ref .nat [] "stride_bn")) (Op.constNat 18446744073709551616)))
            (Op.constNat 18446744073709551616)))
        s13 m (bPtrsV 0)
        (by
          simp [s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6]
          apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul,
            IntegralDType.mod, offBnV, offKV, Tile.vec, bPtrsV, Broadcast.leftIndex, Broadcast.rightIndex, Nat.zero_add, Nat.zero_mul]
          have h1 : ik.val * p.weightInner ≤ p.blockInner * p.weightInner :=
            Nat.mul_le_mul_right _ (Nat.le_of_lt ik.isLt)
          have h2 : (pn * p.blockColumns + jn.val) * p.weightColumn ≤ nN * p.blockColumns * p.weightColumn :=
            Nat.mul_le_mul_right _ (Nat.le_of_lt (hpnCoordLt jn))
          have hSum : ik.val * p.weightInner + (pn * p.blockColumns + jn.val) * p.weightColumn < 18446744073709551616 :=
            Nat.lt_of_le_of_lt (Nat.add_le_add h1 h2) hV.bOff_lt
          simp only [Nat.mod_eq_of_lt (show ik.val * p.weightInner < 18446744073709551616 by omega),
            Nat.mod_eq_of_lt (show (pn * p.blockColumns + jn.val) * p.weightColumn < 18446744073709551616 by omega),
            Nat.mod_eq_of_lt hSum])
        (by simp [Op.SafeAt])
      have ⟨hS15, hS15'⟩ := stepStmt_assign_pair "accumulator" (Op.full [p.blockRows, p.blockColumns] (Op.const 0))
        s14 m acc0V (by simp [acc0V]; rfl) (by simp [Op.SafeAt])
      -- Read-only K-loop
      let loopInv (k : Nat) (stL : BlockState) : Prop :=
        stL.regs .nat [] "M" = some (Tile.scalar p.rows) ∧
        stL.regs .nat [] "N" = some (Tile.scalar p.columns) ∧
        stL.regs .nat [] "K" = some (Tile.scalar p.innerSize) ∧
        stL.regs .nat [] "stride_ak" = some (Tile.scalar p.inputInner) ∧
        stL.regs .nat [] "stride_bk" = some (Tile.scalar p.weightInner) ∧
        stL.regs .nat [] "stride_cm" = some (Tile.scalar p.outputRow) ∧
        stL.regs .nat [] "stride_cn" = some (Tile.scalar p.outputColumn) ∧
        stL.regs .nat [p.blockRows] "offs_am" = some offAmV ∧
        stL.regs .nat [p.blockColumns] "offs_bn" = some offBnV ∧
        stL.regs .nat [p.blockInner] "offs_k" = some offKV ∧
        stL.regs .ptr [p.blockRows, p.blockInner] "a_ptrs" = some (aPtrsV k) ∧
        stL.regs .ptr [p.blockInner, p.blockColumns] "b_ptrs" = some (bPtrsV k) ∧
        ∃ vAcc, stL.regs .real [p.blockRows, p.blockColumns] "accumulator" = some vAcc
      let loopBody : List Stmt :=
        [Stmt.assign .real [p.blockRows, p.blockInner] "a"
          (Op.load .real (MemAccess.ptr (Op.ref .ptr [p.blockRows, p.blockInner] "a_ptrs"))
            (MaskOpt.maskOther
              (Op.boolAnd Broadcast.nil.consL.consR
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "offs_am")) (Op.ref .nat [] "M"))
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockInner]) 0 (Op.ref .nat [p.blockInner] "offs_k"))
                  (Op.mod IntegralDType.nat Broadcast.nil
                    (Op.sub NumericDType.nat Broadcast.nil
                      (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "K") (Op.constNat 18446744073709551616))
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat p.blockInner)))
                    (Op.constNat 18446744073709551616))))
              ((Op.const 0.0).broadcast [p.blockRows, p.blockInner]))),
         Stmt.assign .real [p.blockInner, p.blockColumns] "b"
          (Op.load .real (MemAccess.ptr (Op.ref .ptr [p.blockInner, p.blockColumns] "b_ptrs"))
            (MaskOpt.maskOther
              (Op.boolAnd Broadcast.nil.consL.consR
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockInner]) 1 (Op.ref .nat [p.blockInner] "offs_k"))
                  (Op.mod IntegralDType.nat Broadcast.nil
                    (Op.sub NumericDType.nat Broadcast.nil
                      (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "K") (Op.constNat 18446744073709551616))
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat p.blockInner)))
                    (Op.constNat 18446744073709551616)))
                (Op.lt ComparableDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "offs_bn")) (Op.ref .nat [] "N")))
              ((Op.const 0.0).broadcast [p.blockInner, p.blockColumns]))),
         Stmt.assign .real [p.blockRows, p.blockColumns] "accumulator"
          (Op.add NumericDType.real Broadcast.nil.consSame.consSame
            (Op.ref .real [p.blockRows, p.blockColumns] "accumulator")
            ((Op.ref .real [p.blockRows, p.blockInner] "a").dot (batch := [])
              (Op.ref .real [p.blockInner, p.blockColumns] "b"))),
         Stmt.assign .ptr [p.blockRows, p.blockInner] "a_ptrs"
          (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [p.blockRows, p.blockInner] "a_ptrs")
            (Op.mod IntegralDType.nat Broadcast.nil
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.ref .nat [] "stride_ak"))
              (Op.constNat 18446744073709551616))),
         Stmt.assign .ptr [p.blockInner, p.blockColumns] "b_ptrs"
          (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [p.blockInner, p.blockColumns] "b_ptrs")
            (Op.mod IntegralDType.nat Broadcast.nil
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.ref .nat [] "stride_bk"))
              (Op.constNat 18446744073709551616)))]
      obtain ⟨sLoop, hLoop, hLoopMem, hLoopInv, hLoopM⟩ :=
        stepForRangeAux_readonly "k" loopBody (readDom p idx) loopInv (cdiv p.innerSize p.blockInner)
          (by
            intro k stL hk ⟨hMR, hNR, hKR, hSakR, hSbkR, hScmR, hScnR, hmOR, hnOR, hkOR, haPR, hbPR, vAcc, hAccR⟩
            have hkMulLe : k * p.blockInner ≤ p.innerSize := Nat.le_of_lt (mul_lt_of_lt_cdiv hV.bk_pos hk)
            have hKSub : (p.innerSize + 18446744073709551616 - k * p.blockInner) % 18446744073709551616 =
                p.innerSize - k * p.blockInner := uint64_sub_eq hkMulLe hV.inner_lt
            let t0 := stL.setReg "k" .nat [] (Tile.scalar k)
            let mkAV : Tile .bool [p.blockRows, p.blockInner] := ⟨fun ⟨im, ⟨ik, _⟩⟩ =>
              decide (pm * p.blockRows + im.val < p.rows) && decide (ik.val < p.innerSize - k * p.blockInner)⟩
            let mkBV : Tile .bool [p.blockInner, p.blockColumns] := ⟨fun ⟨ik, ⟨jn, _⟩⟩ =>
              decide (ik.val < p.innerSize - k * p.blockInner) && decide (pn * p.blockColumns + jn.val < p.columns)⟩
            have hEvalMkA : evalOp
                (Op.boolAnd Broadcast.nil.consL.consR
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "offs_am")) (Op.ref .nat [] "M"))
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [p.blockInner]) 0 (Op.ref .nat [p.blockInner] "offs_k"))
                    (Op.mod IntegralDType.nat Broadcast.nil
                      (Op.sub NumericDType.nat Broadcast.nil
                        (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "K") (Op.constNat 18446744073709551616))
                        (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat p.blockInner)))
                      (Op.constNat 18446744073709551616)))) t0 = some mkAV := by
              simp [t0, hMR, hKR, hmOR, hkOR]
              apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
              simp only [Tile.bop, Tile.cop, ComparableDType.lt, NumericDType.add, NumericDType.sub,
                NumericDType.mul, IntegralDType.mod, Tile.scalar, offAmV, offKV, Tile.vec, mkAV,
                Broadcast.leftIndex, Broadcast.rightIndex, hKSub]
              rfl
            obtain ⟨vA, hLoadA, hLoadAM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [p.blockRows, p.blockInner] "a_ptrs") _
              ((Op.const 0.0).broadcast [p.blockRows, p.blockInner]) .zero (readDom p idx)
              t0 (aPtrsV k) mkAV ⟨fun _ => some (0.0 : ℝ)⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (by simp [t0, haPR]) hEvalMkA
              (by simp only [evalOp_broadcast_l, evalOp_const, Option.bind_some, Tile.scalar])
              (by
                intro ⟨im, ⟨ik, u⟩⟩ hact; cases u
                simp only [mkAV, Bool.and_eq_true, decide_eq_true_eq] at hact
                left; exact ⟨rfl, im, k * p.blockInner + ik.val, hact.1, by omega, rfl⟩)
            let t1 := t0.setReg "a" .real [p.blockRows, p.blockInner] vA
            have hEvalMkB : evalOp
                (Op.boolAnd Broadcast.nil.consL.consR
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [p.blockInner]) 1 (Op.ref .nat [p.blockInner] "offs_k"))
                    (Op.mod IntegralDType.nat Broadcast.nil
                      (Op.sub NumericDType.nat Broadcast.nil
                        (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "K") (Op.constNat 18446744073709551616))
                        (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat p.blockInner)))
                      (Op.constNat 18446744073709551616)))
                  (Op.lt ComparableDType.nat Broadcast.scalarR
                    (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "offs_bn")) (Op.ref .nat [] "N"))) t1 = some mkBV := by
              simp [t1, t0, hKR, hNR, hnOR, hkOR]
              apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
              simp only [Tile.bop, Tile.cop, ComparableDType.lt, NumericDType.add, NumericDType.sub,
                NumericDType.mul, IntegralDType.mod, Tile.scalar, offBnV, offKV, Tile.vec, mkBV,
                Broadcast.leftIndex, Broadcast.rightIndex, hKSub]
              rfl
            obtain ⟨vB, hLoadB, hLoadBM⟩ := evalOp_load_ptr_maskOther_forall
              (Op.ref .ptr [p.blockInner, p.blockColumns] "b_ptrs") _
              ((Op.const 0.0).broadcast [p.blockInner, p.blockColumns]) .zero (readDom p idx)
              t1 (bPtrsV k) mkBV ⟨fun _ => some (0.0 : ℝ)⟩
              (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
              (by simp [t1, t0, hbPR]) hEvalMkB
              (by simp only [evalOp_broadcast_l, evalOp_const, Option.bind_some, Tile.scalar])
              (by
                intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
                simp only [mkBV, Bool.and_eq_true, decide_eq_true_eq] at hact
                right; exact ⟨rfl, jn, k * p.blockInner + ik.val, hact.2, by omega, rfl⟩)
            let t2 := t1.setReg "b" .real [p.blockInner, p.blockColumns] vB
            let vAcc' : Tile .real [p.blockRows, p.blockColumns] :=
              Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame vAcc
                (Tile.dot [] (M := p.blockRows) (K := p.blockInner) (N := p.blockColumns) vA vB)
            have ⟨hB3, hB3M⟩ := stepStmt_assign_forall "accumulator"
              (Op.add NumericDType.real Broadcast.nil.consSame.consSame
                (Op.ref .real [p.blockRows, p.blockColumns] "accumulator")
                ((Op.ref .real [p.blockRows, p.blockInner] "a").dot (batch := [])
                  (Op.ref .real [p.blockInner, p.blockColumns] "b")))
              t2 vAcc' (by
                rw [evalOp_add_l]
                have hDot : evalOp ((Op.ref .real [p.blockRows, p.blockInner] "a").dot (batch := [])
                    (Op.ref .real [p.blockInner, p.blockColumns] "b")) t2 =
                    some (Tile.dot [] (M := p.blockRows) (K := p.blockInner) (N := p.blockColumns) vA vB) := by
                  rw [evalOp_dot_2d]; simp [evalOp_ref, t2, t1, BlockState.setReg]
                have hA2 : evalOp (Op.ref .real [p.blockRows, p.blockColumns] "accumulator") t2 = some vAcc := by
                  simp [evalOp_ref, t2, t1, t0, BlockState.setReg, hAccR]
                rw [hA2]; erw [hDot]; rfl)
              (by rw [Op.SafeAt]; refine ⟨by rw [Op.SafeAt]; trivial, ?_⟩; erw [safeAt_dot]; simp [Op.SafeAt])
            let t3 := t2.setReg "accumulator" .real [p.blockRows, p.blockColumns] vAcc'
            have ⟨hB4, hB4M⟩ := stepStmt_assign_forall "a_ptrs"
              (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [p.blockRows, p.blockInner] "a_ptrs")
                (Op.mod IntegralDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.ref .nat [] "stride_ak"))
                  (Op.constNat 18446744073709551616))) t3 (aPtrsV (k + 1))
              (by
                simp [t3, t2, t1, t0, haPR, hSakR]
                apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
                simp only [aPtrsV, Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul,
                  IntegralDType.mod, Broadcast.leftIndex,
                  Nat.mod_eq_of_lt (show p.blockInner * p.inputInner < 18446744073709551616 from hAKLt)]
                exact Prod.ext rfl (by ring))
              (by simp [Op.SafeAt])
            let t4 := t3.setReg "a_ptrs" .ptr [p.blockRows, p.blockInner] (aPtrsV (k + 1))
            have ⟨hB5, hB5M⟩ := stepStmt_assign_forall "b_ptrs"
              (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [p.blockInner, p.blockColumns] "b_ptrs")
                (Op.mod IntegralDType.nat Broadcast.nil
                  (Op.mul NumericDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.ref .nat [] "stride_bk"))
                  (Op.constNat 18446744073709551616))) t4 (bPtrsV (k + 1))
              (by
                simp [t4, t3, t2, t1, t0, hbPR, hSbkR]
                apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
                simp only [bPtrsV, Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.mul,
                  IntegralDType.mod, Broadcast.leftIndex,
                  Nat.mod_eq_of_lt (show p.blockInner * p.weightInner < 18446744073709551616 from hBKLt)]
                exact Prod.ext rfl (by ring))
              (by simp [Op.SafeAt])
            let t5 := t4.setReg "b_ptrs" .ptr [p.blockInner, p.blockColumns] (bPtrsV (k + 1))
            refine ⟨t5, ?_, rfl, ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, vAcc', ?_⟩, ?_⟩
            · have hB1 := (stepStmt_assign_eq_pair "a" _ t0 t0.mem vA hLoadA hLoadA).1
              have hB2 := (stepStmt_assign_eq_pair "b" _ t1 t1.mem vB hLoadB hLoadB).1
              exact (stepStmts.cons_some hB1).trans <| (stepStmts.cons_some hB2).trans <|
                (stepStmts.cons_some hB3).trans <| (stepStmts.cons_some hB4).trans <|
                (stepStmts.cons_some hB5).trans stepStmts.nil
            · simp [t5, t4, t3, t2, t1, t0, hMR]
            · simp [t5, t4, t3, t2, t1, t0, hNR]
            · simp [t5, t4, t3, t2, t1, t0, hKR]
            · simp [t5, t4, t3, t2, t1, t0, hSakR]
            · simp [t5, t4, t3, t2, t1, t0, hSbkR]
            · simp [t5, t4, t3, t2, t1, t0, hScmR]
            · simp [t5, t4, t3, t2, t1, t0, hScnR]
            · simp [t5, t4, t3, t2, t1, t0, hmOR]
            · simp [t5, t4, t3, t2, t1, t0, hnOR]
            · simp [t5, t4, t3, t2, t1, t0, hkOR]
            · simp [t5, t4]
            · simp [t5]
            · simp [t5, t4, t3]
            · intro m' hAg'
              have hB1' := (stepStmt_assign_eq_pair "a" _ t0 m' vA hLoadA
                (hLoadAM m' (by simpa [t0] using hAg'))).2
              have hB2' := (stepStmt_assign_eq_pair "b" _ t1 m' vB hLoadB
                (hLoadBM m' (by simpa [t1, t0] using hAg'))).2
              change stepStmts loopBody { t0 with mem := m' } = some { t5 with mem := m' }
              exact (stepStmts.cons_some hB1').trans <| (stepStmts.cons_some hB2').trans <|
                (stepStmts.cons_some (hB3M m')).trans <| (stepStmts.cons_some (hB4M m')).trans <|
                (stepStmts.cons_some (hB5M m')).trans stepStmts.nil)
          0 s15 (Nat.zero_le _)
          ⟨by simp [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4, u3, u2, u1],
           by simp [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4, u3, u2],
           by simp [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4, u3],
           by simp [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5],
           by simp [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6],
           by simp [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8],
           by simp [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9],
           by simp [s15, s14, s13, s12, s11, s10],
           by simp [s15, s14, s13, s12, s11],
           by simp [s15, s14, s13, s12],
           by simp [s15, s14, s13],
           by simp [s15, s14],
           acc0V, by simp [s15]⟩
      rcases hLoopInv with ⟨hML, hNL, _, _, _, hScmL, hScnL, hmOL, hnOL, _, _, _, vAccL, hAccL⟩
      let cPtrsV : Tile .ptr [p.blockRows, p.blockColumns] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        (p.output, (pm * p.blockRows + im.val) * p.outputRow + (pn * p.blockColumns + jn.val) * p.outputColumn)⟩
      let cMaskV : Tile .bool [p.blockRows, p.blockColumns] := ⟨fun ⟨im, ⟨jn, _⟩⟩ =>
        decide (pm * p.blockRows + im.val < p.rows) && decide (pn * p.blockColumns + jn.val < p.columns)⟩
      let s16 := sLoop.setReg "c_ptrs" .ptr [p.blockRows, p.blockColumns] cPtrsV
      let s17 := s16.setReg "c_mask" .bool [p.blockRows, p.blockColumns] cMaskV
      have ⟨hS16, hS16'⟩ := stepStmt_assign_pair "c_ptrs"
        (Op.ptrAdd Broadcast.scalarL (Op.ptrBase p.output)
          (Op.mod IntegralDType.nat Broadcast.scalarR
            (Op.add NumericDType.nat Broadcast.nil.consL.consR
              (Op.mod IntegralDType.nat Broadcast.scalarR
                (Op.mul NumericDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "offs_am"))
                  (Op.ref .nat [] "stride_cm")) (Op.constNat 18446744073709551616))
              (Op.mod IntegralDType.nat Broadcast.scalarR
                (Op.mul NumericDType.nat Broadcast.scalarR
                  (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "offs_bn"))
                  (Op.ref .nat [] "stride_cn")) (Op.constNat 18446744073709551616)))
            (Op.constNat 18446744073709551616)))
        sLoop m cPtrsV
        (by
          simp [hmOL, hnOL, hScmL, hScnL]
          apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul,
            IntegralDType.mod, offAmV, offBnV, Tile.vec, cPtrsV, Broadcast.leftIndex, Broadcast.rightIndex, Nat.zero_add]
          have h1 : (pm * p.blockRows + im.val) * p.outputRow ≤ nM * p.blockRows * p.outputRow :=
            Nat.mul_le_mul_right _ (Nat.le_of_lt (hpmCoordLt im))
          have h2 : (pn * p.blockColumns + jn.val) * p.outputColumn ≤ nN * p.blockColumns * p.outputColumn :=
            Nat.mul_le_mul_right _ (Nat.le_of_lt (hpnCoordLt jn))
          have hSum : (pm * p.blockRows + im.val) * p.outputRow + (pn * p.blockColumns + jn.val) * p.outputColumn < 18446744073709551616 :=
            Nat.lt_of_le_of_lt (Nat.add_le_add h1 h2) hV.cOff_lt
          simp only [Nat.mod_eq_of_lt (show (pm * p.blockRows + im.val) * p.outputRow < 18446744073709551616 by omega),
            Nat.mod_eq_of_lt (show (pn * p.blockColumns + jn.val) * p.outputColumn < 18446744073709551616 by omega),
            Nat.mod_eq_of_lt hSum])
        (by simp [Op.SafeAt])
      have ⟨hS17, hS17'⟩ := stepStmt_assign_pair "c_mask"
        (Op.boolAnd Broadcast.nil.consL.consR
          (Op.lt ComparableDType.nat Broadcast.scalarR
            (Op.expandDim (shape := [p.blockRows]) 1 (Op.ref .nat [p.blockRows] "offs_am")) (Op.ref .nat [] "M"))
          (Op.lt ComparableDType.nat Broadcast.scalarR
            (Op.expandDim (shape := [p.blockColumns]) 0 (Op.ref .nat [p.blockColumns] "offs_bn")) (Op.ref .nat [] "N")))
        s16 m cMaskV
        (by
          simp [s16, hmOL, hnOL, hML, hNL]
          apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp only [Tile.bop, Tile.cop, ComparableDType.lt, Tile.scalar, offAmV, offBnV,
            Tile.vec, cMaskV, Broadcast.leftIndex, Broadcast.rightIndex]
          rfl)
        (by simp [Op.SafeAt])
      obtain ⟨F, F', hStore, hStore', hW, _, _, _, _, _, _, _, _, _, hEq⟩ :=
        stepStmt_store_ptr_mask_structural
          (Op.ref .ptr [p.blockRows, p.blockColumns] "c_ptrs")
          (Op.ref .real [p.blockRows, p.blockColumns] "accumulator")
          (Op.ref .bool [p.blockRows, p.blockColumns] "c_mask")
          (own p idx) s17 m cPtrsV vAccL cMaskV
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          (by simp [s17, s16]) (by simp [s17, s16, hAccL]) (by simp [s17])
          (by
            intro ⟨im, ⟨jn, u⟩⟩ hact; cases u
            simp only [cMaskV, Bool.and_eq_true, decide_eq_true_eq] at hact
            exact ⟨rfl, im, jn, hact.1, hact.2, rfl⟩)
          (by
            intro r o ⟨hr, im, jn, hm, hn, ho⟩
            change pm * p.blockRows + im.val < p.rows at hm
            change pn * p.blockColumns + jn.val < p.columns at hn
            refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, ?_, ?_⟩
            · simp only [cMaskV, hm, hn, decide_true, Bool.and_self]
            · exact Prod.ext hr.symm ho.symm)
      have hKStop : ∀ (stK : BlockState),
          stK.regs .nat [] "K" = some (Tile.scalar p.innerSize) →
          evalOp (Op.div NumericDType.nat Broadcast.nil
            (Op.sub NumericDType.nat Broadcast.nil
              (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "K") (Op.constNat p.blockInner))
              (Op.constNat 1))
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.constNat 0)).natRequire
              (Op.constNat p.blockInner))) stK = some (Tile.scalar (cdiv p.innerSize p.blockInner)) := by
        intro stK hK
        have hreq := evalOp_natRequire_ne_zero (Op.constNat p.blockInner) stK p.blockInner (by simp) hV.bk_pos
        simp only [evalOp_div, evalOp_sub, evalOp_add, evalOp_constNat, evalOp_ref, hK, hreq]; rfl
      have hK15 : s15.regs .nat [] "K" = some (Tile.scalar p.innerSize) := by
        simp [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, u9, u8, u7, u6, u5, u4, u3]
      have hLoopStep : stepStmt (Stmt.forRangeDyn "k" (Op.constNat 0)
          (Op.div NumericDType.nat Broadcast.nil
            (Op.sub NumericDType.nat Broadcast.nil
              (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "K") (Op.constNat p.blockInner))
              (Op.constNat 1))
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.constNat 0)).natRequire
              (Op.constNat p.blockInner)))
          (Op.constNat 1) loopBody) s15 = some sLoop := by
        rw [stepStmt]; simp only [evalOp_constNat, hKStop s15 hK15]; exact hLoop
      have hLoopStep' : stepStmt (Stmt.forRangeDyn "k" (Op.constNat 0)
          (Op.div NumericDType.nat Broadcast.nil
            (Op.sub NumericDType.nat Broadcast.nil
              (Op.add NumericDType.nat Broadcast.nil (Op.ref .nat [] "K") (Op.constNat p.blockInner))
              (Op.constNat 1))
            ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat p.blockInner) (Op.constNat 0)).natRequire
              (Op.constNat p.blockInner)))
          (Op.constNat 1) loopBody) { s15 with mem := m } = some { sLoop with mem := m } := by
        rw [stepStmt]; simp only [evalOp_constNat, hKStop { s15 with mem := m } hK15]
        exact hLoopM m (by simpa [s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
          u9, u8, u7, u6, u5, u4, u3, u2, u1, a9, a8, a7, a6, a5, a4, a3, a2, a1] using hAgree)
      refine ⟨F, F', ?_, ?_, ?_, hEq⟩
      · rw [stepStmts.cons_some hA1, stepStmts.cons_some hA2, stepStmts.cons_some hA3,
            stepStmts.cons_some hA4, stepStmts.cons_some hA5, stepStmts.cons_some hA6,
            stepStmts.cons_some hA7, stepStmts.cons_some hA8, stepStmts.cons_some hA9,
            stepStmts.cons_some hU1, stepStmts.cons_some hU2, stepStmts.cons_some hU3,
            stepStmts.cons_some hU4, stepStmts.cons_some hU5, stepStmts.cons_some hU6,
            stepStmts.cons_some hU7, stepStmts.cons_some hU8, stepStmts.cons_some hU9,
            stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
            stepStmts.cons_some hS4, stepStmts.cons_some hS5, stepStmts.cons_some hS6,
            stepStmts.cons_some hS7, stepStmts.cons_some hS8, stepStmts.cons_some hS9,
            stepStmts.cons_some hS10, stepStmts.cons_some hS11, stepStmts.cons_some hS12]
        erw [stepStmts.cons_some hS13, stepStmts.cons_some hS14]
        rw [stepStmts.cons_some hS15]
        erw [stepStmts.cons_some hLoopStep, stepStmts.cons_some hS16, stepStmts.cons_some hS17]
        rw [stepStmts.cons_some hStore]
        exact stepStmts.nil
      · rw [stepStmts.cons_some hA1', stepStmts.cons_some hA2', stepStmts.cons_some hA3',
            stepStmts.cons_some hA4', stepStmts.cons_some hA5', stepStmts.cons_some hA6',
            stepStmts.cons_some hA7', stepStmts.cons_some hA8', stepStmts.cons_some hA9',
            stepStmts.cons_some hU1', stepStmts.cons_some hU2', stepStmts.cons_some hU3',
            stepStmts.cons_some hU4', stepStmts.cons_some hU5', stepStmts.cons_some hU6',
            stepStmts.cons_some hU7', stepStmts.cons_some hU8', stepStmts.cons_some hU9',
            stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
            stepStmts.cons_some hS4', stepStmts.cons_some hS5', stepStmts.cons_some hS6',
            stepStmts.cons_some hS7', stepStmts.cons_some hS8', stepStmts.cons_some hS9',
            stepStmts.cons_some hS10', stepStmts.cons_some hS11', stepStmts.cons_some hS12']
        erw [stepStmts.cons_some hS13', stepStmts.cons_some hS14']
        rw [stepStmts.cons_some hS15']
        erw [stepStmts.cons_some hLoopStep', stepStmts.cons_some hS16', stepStmts.cons_some hS17']
        rw [stepStmts.cons_some hStore']
        exact stepStmts.nil
      · intro r o hnot
        have h1 := hW r o hnot
        have h2 : s17.mem r o = st0.mem r o := by
          simp only [s17, s16, hLoopMem, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
            u9, u8, u7, u6, u5, u4, u3, u2, u1, a9, a8, a7, a6, a5, a4, a3, a2, a1, BlockState.setReg]
        exact h2.symm.trans h1
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne ⟨r, o⟩
      ⟨_, im₁, jn₁, hm₁, hn₁, ho₁⟩ ⟨_, im₂, jn₂, hm₂, hn₂, ho₂⟩
    dsimp only at hm₁ hn₁ ho₁ hm₂ hn₂ ho₂
    have hrc := hLayout _ _ _ _ hm₁ hn₁ hm₂ hn₂ (ho₁.symm.trans ho₂)
    have hpm := (block_coord_inj im₁.isLt im₂.isLt hrc.1).1
    have hpn := (block_coord_inj jn₁.isLt jn₂.isLt hrc.2).1
    have hpid := swizzle1_inj hNN hV.gm_pos (grid1_pid0_lt idx₁) (grid1_pid0_lt idx₂) hpm hpn
    exact hne (grid1_ext hpid)

end Row3MatmulTriton2

/-! ## Section 8: Row 1 — `triton_matmul` -/

namespace Row1TritonMatmul

open VeriTile.Bench.TritonBenchG.TritonMatmul.Repair.Source

/-- Runtime scalar register bindings supplied to `triton_matmul` (`with_triton_signature`). -/
structure RuntimeArgs (s : BlockState)
    (M N K sam sak sbk sbn scm scn : Nat) : Prop where
  hM : s.regs .int [] "M" = some (Tile.scalar (Int.ofNat M))
  hN : s.regs .int [] "N" = some (Tile.scalar (Int.ofNat N))
  hK : s.regs .int [] "K" = some (Tile.scalar (Int.ofNat K))
  hsam : s.regs .int [] "stride_am" = some (Tile.scalar (Int.ofNat sam))
  hsak : s.regs .int [] "stride_ak" = some (Tile.scalar (Int.ofNat sak))
  hsbk : s.regs .int [] "stride_bk" = some (Tile.scalar (Int.ofNat sbk))
  hsbn : s.regs .int [] "stride_bn" = some (Tile.scalar (Int.ofNat sbn))
  hscm : s.regs .int [] "stride_cm" = some (Tile.scalar (Int.ofNat scm))
  hscn : s.regs .int [] "stride_cn" = some (Tile.scalar (Int.ofNat scn))

/-- Per-program owned output footprint for `triton_matmul`. -/
def own (c_ptr : RegionName) (M N scm scn BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN]⟩) : WriteFootprint :=
  let pm := swizzleM1 (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  let pn := swizzleN (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  fun a =>
    a.1 = c_ptr ∧
    ∃ im : Fin BM, ∃ jn : Fin BN,
      pm * BM + im.val < M ∧ pn * BN + jn.val < N ∧
      a.2 = (pm * BM + im.val) * scm + (pn * BN + jn.val) * scn

/-- Tight per-program read domain for `triton_matmul`: clamped A-rows for tile `pm` and
clamped B-cols for tile `pn` across `k < K`. -/
def readDom (a_ptr b_ptr : RegionName) (M N K sam sak sbk sbn BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN]⟩) : WriteFootprint :=
  let pm := swizzleM1 (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  let pn := swizzleN (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  fun a =>
    (a.1 = a_ptr ∧
      ∃ im : Fin BM, ∃ k : Nat, k < K ∧
        a.2 = (if pm * BM + im.val < M then pm * BM + im.val else 0) * sam + k * sak) ∨
    (a.1 = b_ptr ∧
      ∃ jn : Fin BN, ∃ k : Nat, k < K ∧
        a.2 = k * sbk + (if pn * BN + jn.val < N then pn * BN + jn.val else 0) * sbn)

/-- `triton_matmul`'s quoted `rawKernel` projects cleanly through `toAlgorithm?` for all `dtype`. -/
theorem triton_matmul_toAlgorithm_ok (dtype : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (BM BN BK GM : Nat) :
    let ck := rawKernel dtype a_ptr b_ptr c_ptr BM BN BK GM
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  by_cases hdt : dtype = FloatDType.f8e4 <;>
    simp [rawKernel, hdt, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]

/-- Shared body builder parameterized by epilogue cast dtype `cDt` (`.f8e4` vs `.fp16`). -/
private def loweredKernel (dtype cDt : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (BM BN BK GM : Nat) : Kernel :=
  { inputs := [a_ptr, b_ptr]
    outputs := [c_ptr]
    body :=
      [Stmt.assign .int [] "pid" (Op.programId 0).castNatToInt,
       Stmt.ifThen (Op.constBool Bool.true)
         [Stmt.assign .int [] "M" (Op.ref .int [] "M"),
          Stmt.assign .int [] "N" (Op.ref .int [] "N"),
          Stmt.assign .int [] "K" (Op.ref .int [] "K")],
       Stmt.ifThen (Op.constBool Bool.true)
         [Stmt.assign .int [] "stride_am" (Op.ref .int [] "stride_am"),
          Stmt.assign .int [] "stride_ak" (Op.ref .int [] "stride_ak")],
       Stmt.ifThen (Op.constBool Bool.true)
         [Stmt.assign .int [] "stride_bk" (Op.ref .int [] "stride_bk"),
          Stmt.assign .int [] "stride_bn" (Op.ref .int [] "stride_bn")],
       Stmt.ifThen (Op.constBool Bool.true)
         [Stmt.assign .int [] "stride_cm" (Op.ref .int [] "stride_cm"),
          Stmt.assign .int [] "stride_cn" (Op.ref .int [] "stride_cn")],
       Stmt.assign .int [] "num_pid_m"
         (Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref .int [] "M")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BM).castNatToInt
               (Op.constInt 0)).intRequire (Op.constNat BM).castNatToInt))
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "M")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BM).castNatToInt
                 (Op.constInt 0)).intRequire (Op.constNat BM).castNatToInt))
             (Op.constInt 0)).boolToInt),
       Stmt.assign .int [] "num_pid_n"
         (Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref .int [] "N")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BN).castNatToInt
               (Op.constInt 0)).intRequire (Op.constNat BN).castNatToInt))
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "N")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BN).castNatToInt
                 (Op.constInt 0)).intRequire (Op.constNat BN).castNatToInt))
             (Op.constInt 0)).boolToInt),
       Stmt.assign .int [] "num_pid_in_group"
         (Op.mul NumericDType.int Broadcast.nil (Op.constNat GM).castNatToInt
           (Op.ref .int [] "num_pid_n")),
       Stmt.assign .int [] "group_id"
         (Op.truncDiv Broadcast.nil (Op.ref .int [] "pid")
           ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
             (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group"))),
       Stmt.assign .int [] "first_pid_m"
         (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "group_id")
           (Op.constInt (Int.ofNat GM))),
       Stmt.assign .int [] "group_size_m"
         ((Op.lt ComparableDType.int Broadcast.nil
             (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
               (Op.ref .int [] "first_pid_m"))
             (Op.constNat GM).castNatToInt).where
           (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
             (Op.ref .int [] "first_pid_m"))
           (Op.constNat GM).castNatToInt),
       Stmt.assign .int [] "pid_m"
         (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "first_pid_m")
           (Op.truncMod Broadcast.nil (Op.ref .int [] "pid")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
               (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m")))),
       Stmt.assign .int [] "pid_n"
         (Op.truncDiv Broadcast.nil
           (Op.truncMod Broadcast.nil (Op.ref .int [] "pid")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
               (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
           ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
             (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m"))),
       Stmt.assign .int [] "start_m"
         (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m")
           (Op.constInt (Int.ofNat BM))),
       Stmt.assign .int [] "start_n"
         (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n")
           (Op.constInt (Int.ofNat BN))),
       Stmt.assign .int [BM] "lanes_m" (Op.arange BM).castNatToInt,
       Stmt.assign .int [BN] "lanes_n" (Op.arange BN).castNatToInt,
       Stmt.assign .bool [BM] "mask_m"
         (Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BM] "lanes_m")
           (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "M")
             (Op.ref .int [] "start_m"))),
       Stmt.assign .bool [BN] "mask_n"
         (Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BN] "lanes_n")
           (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "N")
             (Op.ref .int [] "start_n"))),
       Stmt.assign .int [BM] "offs_am"
         (Op.add NumericDType.int Broadcast.nil.consSame
           ((Op.ref .bool [BM] "mask_m").where
             ((Op.ref .int [] "start_m").broadcast [BM]) ((Op.constInt 0).broadcast [BM]))
           ((Op.ref .bool [BM] "mask_m").where (Op.ref .int [BM] "lanes_m")
             ((Op.constInt 0).broadcast [BM]))),
       Stmt.assign .int [BN] "offs_bn"
         (Op.add NumericDType.int Broadcast.nil.consSame
           ((Op.ref .bool [BN] "mask_n").where
             ((Op.ref .int [] "start_n").broadcast [BN]) ((Op.constInt 0).broadcast [BN]))
           ((Op.ref .bool [BN] "mask_n").where (Op.ref .int [BN] "lanes_n")
             ((Op.constInt 0).broadcast [BN]))),
       Stmt.assign .int [BK] "offs_k" (Op.arange BK).castNatToInt,
       Stmt.assign .real [BM, BN] "accumulator" (Op.full [BM, BN] (Op.const 0)),
       Stmt.assign .int [] "blocks_k"
         (Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref .int [] "K")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BK).castNatToInt
               (Op.constInt 0)).intRequire (Op.constNat BK).castNatToInt))
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "K")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BK).castNatToInt
                 (Op.constInt 0)).intRequire (Op.constNat BK).castNatToInt))
             (Op.constInt 0)).boolToInt),
       Stmt.forRangeInt "k" (Op.constInt (Int.ofNat 0)) (Op.ref .int [] "blocks_k") (Op.constNat 1)
         [Stmt.assign .int [] "base_k"
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k")
              (Op.constNat BK).castNatToInt),
          Stmt.assign .bool [BK] "mask_k"
            (Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "offs_k")
              (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "K")
                (Op.ref .int [] "base_k"))),
          Stmt.assign .int [BK] "safe_k"
            (Op.add NumericDType.int Broadcast.nil.consSame
              ((Op.ref .bool [BK] "mask_k").where
                ((Op.ref .int [] "base_k").broadcast [BK]) ((Op.constInt 0).broadcast [BK]))
              ((Op.ref .bool [BK] "mask_k").where (Op.ref .int [BK] "offs_k")
                ((Op.constInt 0).broadcast [BK]))),
          Stmt.assign .ptr [BM, BK] "a_ptrs"
            (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
              (Op.add NumericDType.int Broadcast.nil.consL.consR
                (Op.mul NumericDType.int Broadcast.scalarR
                  (Op.expandDim 1 (Op.ref .int [BM] "offs_am")) (Op.ref .int [] "stride_am"))
                (Op.mul NumericDType.int Broadcast.scalarR
                  (Op.expandDim 0 (Op.ref .int [BK] "safe_k")) (Op.ref .int [] "stride_ak"))).castIntToNat),
          Stmt.assign .ptr [BK, BN] "b_ptrs"
            (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
              (Op.add NumericDType.int Broadcast.nil.consL.consR
                (Op.mul NumericDType.int Broadcast.scalarR
                  (Op.expandDim 1 (Op.ref .int [BK] "safe_k")) (Op.ref .int [] "stride_bk"))
                (Op.mul NumericDType.int Broadcast.scalarR
                  (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")) (Op.ref .int [] "stride_bn"))).castIntToNat),
          Stmt.assign dtype.toTileDType [BM, BK] "a"
            (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.expandDim 0 (Op.ref .bool [BK] "mask_k")))
                ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BM, BK]))),
          Stmt.assign dtype.toTileDType [BK, BN] "b"
            (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.expandDim 1 (Op.ref .bool [BK] "mask_k")))
                ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BK, BN]))),
          Stmt.assign .real [BM, BN] "accumulator"
            (Op.dotAcc (batch := []) dtype dtype .real (Op.ref dtype.toTileDType [BM, BK] "a")
              (Op.ref dtype.toTileDType [BK, BN] "b") (Op.ref .real [BM, BN] "accumulator"))],
       Stmt.assign cDt.toTileDType [BM, BN] "c"
         (Op.castFloat .real cDt
           (Op.withPrecision .real IndexComputePrecision.fp32 (Op.ref .real [BM, BN] "accumulator"))),
       Stmt.assign .ptr [BM, BN] "c_ptrs"
         (Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr)
           (Op.add NumericDType.int Broadcast.nil.consL.consR
             (Op.mul NumericDType.int Broadcast.scalarL (Op.ref .int [] "stride_cm")
               (Op.expandDim 1 (Op.ref .int [BM] "offs_am")))
             (Op.mul NumericDType.int Broadcast.scalarL (Op.ref .int [] "stride_cn")
               (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")))).castIntToNat),
       Stmt.assign .bool [BM, BN] "c_mask"
         (Op.boolAnd Broadcast.nil.consL.consR
           (Op.expandDim 1 (Op.ref .bool [BM] "mask_m"))
           (Op.expandDim 0 (Op.ref .bool [BN] "mask_n"))),
       Stmt.store dtype.toTileDType [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
         (Op.castFloat cDt dtype
           (Op.withPrecision cDt IndexComputePrecision.fp32 (Op.ref cDt.toTileDType [BM, BN] "c")))
         (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))] }

private theorem loweredKernel_structural (dtype cDt : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn BM BN BK GM : Nat)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK) (hGM : 0 < GM)
    (hLayout : Layout2DInjective M N scm scn)
    (s : BlockState) (hArgs : RuntimeArgs s M N K sam sak sbk sbn scm scn) :
    GridStructural (loweredKernel dtype cDt a_ptr b_ptr c_ptr BM BN BK GM)
      ⟨[cdiv M BM * cdiv N BN]⟩
      (own c_ptr M N scm scn BM BN GM) (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM) s := by
  have hNN : 0 < cdiv N BN := cdiv_pos hN hBN
  have hNM : 0 < cdiv M BM := cdiv_pos hM hBM
  apply GridStructural.ofProgram
  · intro st idx hRegs _
    set st0 := st.withGridIndex idx
    set pid := idx.toPids 0
    have hpidLt : pid < cdiv M BM * cdiv N BN := grid1_pid0_lt idx
    have hst0_p0 : st0.pids 0 = pid :=
      BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_one⟩
    have hst0_regs : st0.regs = s.regs := hRegs
    let nM := cdiv M BM
    let nN := cdiv N BN
    let nK := cdiv K BK
    let npg := GM * nN
    let gid := pid / npg
    let fpm := gid * GM
    let gsm := min (nM - fpm) GM
    let pm := swizzleM1 nM nN GM pid
    let pn := swizzleN nM nN GM pid
    obtain ⟨hnpgPos, hfpmLt, hgsmPos, _⟩ := swizzle_group_bounds hNN hGM hpidLt
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM idx (r, o) → m r o = st0.mem r o) →
        ∃ F F', exec (loweredKernel dtype cDt a_ptr b_ptr c_ptr BM BN BK GM) st0 = some F ∧
          exec (loweredKernel dtype cDt a_ptr b_ptr c_ptr BM BN BK GM) { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own c_ptr M N scm scn BM BN GM idx) st0 F ∧
          ∀ r o, own c_ptr M N scm scn BM BN GM idx (r, o) → F'.mem r o = F.mem r o := by
      intro m hAgree
      unfold exec loweredKernel
      -- 1: pid
      let s1 := st0.setReg "pid" .int [] (Tile.scalar (Int.ofNat pid))
      have ⟨hS1, hS1'⟩ := stepStmt_assign_pair "pid" (Op.programId 0).castNatToInt st0 m
        (Tile.scalar (Int.ofNat pid)) (by simp [hst0_p0]) (by simp [Op.SafeAt])
      -- 2..5: four trivial ifThen(Bool.true) scalar re-binds
      have hIf1_eval : ∀ (stx : BlockState), stx.regs = s1.regs →
          stepStmt (Stmt.ifThen (Op.constBool Bool.true)
            [Stmt.assign .int [] "M" (Op.ref .int [] "M"),
             Stmt.assign .int [] "N" (Op.ref .int [] "N"),
             Stmt.assign .int [] "K" (Op.ref .int [] "K")]) stx =
          some (((stx.setReg "M" .int [] (Tile.scalar (Int.ofNat M))).setReg "N" .int []
            (Tile.scalar (Int.ofNat N))).setReg "K" .int [] (Tile.scalar (Int.ofNat K))) := by
        intro stx hrx
        rw [stepStmt]; simp only [evalOp_constBool_l, Tile.scalar]
        have ha : stepStmt (Stmt.assign .int [] "M" (Op.ref .int [] "M")) stx =
            some (stx.setReg "M" .int [] (Tile.scalar (Int.ofNat M))) := by
          rw [stepStmt]; simp [evalOp_ref, hrx, s1, BlockState.setReg, hst0_regs, hArgs.hM]
        have hb : stepStmt (Stmt.assign .int [] "N" (Op.ref .int [] "N"))
            (stx.setReg "M" .int [] (Tile.scalar (Int.ofNat M))) =
            some ((stx.setReg "M" .int [] (Tile.scalar (Int.ofNat M))).setReg "N" .int []
              (Tile.scalar (Int.ofNat N))) := by
          rw [stepStmt]; simp [evalOp_ref, hrx, s1, BlockState.setReg, hst0_regs, hArgs.hN]
        have hc : stepStmt (Stmt.assign .int [] "K" (Op.ref .int [] "K"))
            ((stx.setReg "M" .int [] (Tile.scalar (Int.ofNat M))).setReg "N" .int []
              (Tile.scalar (Int.ofNat N))) =
            some (((stx.setReg "M" .int [] (Tile.scalar (Int.ofNat M))).setReg "N" .int []
              (Tile.scalar (Int.ofNat N))).setReg "K" .int [] (Tile.scalar (Int.ofNat K))) := by
          rw [stepStmt]; simp [evalOp_ref, hrx, s1, BlockState.setReg, hst0_regs, hArgs.hK]
        rw [stepStmts.cons_some ha, stepStmts.cons_some hb, stepStmts.cons_some hc]; exact stepStmts.nil
      let s2 := ((s1.setReg "M" .int [] (Tile.scalar (Int.ofNat M))).setReg "N" .int []
        (Tile.scalar (Int.ofNat N))).setReg "K" .int [] (Tile.scalar (Int.ofNat K))
      have hS2 := hIf1_eval s1 rfl
      have hS2' : stepStmt (Stmt.ifThen (Op.constBool Bool.true)
          [Stmt.assign .int [] "M" (Op.ref .int [] "M"),
           Stmt.assign .int [] "N" (Op.ref .int [] "N"),
           Stmt.assign .int [] "K" (Op.ref .int [] "K")]) { s1 with mem := m } =
          some { s2 with mem := m } := hIf1_eval { s1 with mem := m } rfl
      have hIf2_eval : ∀ (stx : BlockState), stx.regs = s2.regs →
          stepStmt (Stmt.ifThen (Op.constBool Bool.true)
            [Stmt.assign .int [] "stride_am" (Op.ref .int [] "stride_am"),
             Stmt.assign .int [] "stride_ak" (Op.ref .int [] "stride_ak")]) stx =
          some ((stx.setReg "stride_am" .int [] (Tile.scalar (Int.ofNat sam))).setReg "stride_ak" .int []
            (Tile.scalar (Int.ofNat sak))) := by
        intro stx hrx
        rw [stepStmt]; simp only [evalOp_constBool_l, Tile.scalar]
        have ha : stepStmt (Stmt.assign .int [] "stride_am" (Op.ref .int [] "stride_am")) stx =
            some (stx.setReg "stride_am" .int [] (Tile.scalar (Int.ofNat sam))) := by
          rw [stepStmt]; simp [evalOp_ref, hrx, s2, s1, BlockState.setReg, hst0_regs, hArgs.hsam]
        have hb : stepStmt (Stmt.assign .int [] "stride_ak" (Op.ref .int [] "stride_ak"))
            (stx.setReg "stride_am" .int [] (Tile.scalar (Int.ofNat sam))) =
            some ((stx.setReg "stride_am" .int [] (Tile.scalar (Int.ofNat sam))).setReg "stride_ak" .int []
              (Tile.scalar (Int.ofNat sak))) := by
          rw [stepStmt]; simp [evalOp_ref, hrx, s2, s1, BlockState.setReg, hst0_regs, hArgs.hsak]
        rw [stepStmts.cons_some ha, stepStmts.cons_some hb]; exact stepStmts.nil
      let s3 := (s2.setReg "stride_am" .int [] (Tile.scalar (Int.ofNat sam))).setReg "stride_ak" .int []
        (Tile.scalar (Int.ofNat sak))
      have hS3 := hIf2_eval s2 rfl
      have hS3' : stepStmt (Stmt.ifThen (Op.constBool Bool.true)
          [Stmt.assign .int [] "stride_am" (Op.ref .int [] "stride_am"),
           Stmt.assign .int [] "stride_ak" (Op.ref .int [] "stride_ak")]) { s2 with mem := m } =
          some { s3 with mem := m } := hIf2_eval { s2 with mem := m } rfl
      have hIf3_eval : ∀ (stx : BlockState), stx.regs = s3.regs →
          stepStmt (Stmt.ifThen (Op.constBool Bool.true)
            [Stmt.assign .int [] "stride_bk" (Op.ref .int [] "stride_bk"),
             Stmt.assign .int [] "stride_bn" (Op.ref .int [] "stride_bn")]) stx =
          some ((stx.setReg "stride_bk" .int [] (Tile.scalar (Int.ofNat sbk))).setReg "stride_bn" .int []
            (Tile.scalar (Int.ofNat sbn))) := by
        intro stx hrx
        rw [stepStmt]; simp only [evalOp_constBool_l, Tile.scalar]
        have ha : stepStmt (Stmt.assign .int [] "stride_bk" (Op.ref .int [] "stride_bk")) stx =
            some (stx.setReg "stride_bk" .int [] (Tile.scalar (Int.ofNat sbk))) := by
          rw [stepStmt]; simp [evalOp_ref, hrx, s3, s2, s1, BlockState.setReg, hst0_regs, hArgs.hsbk]
        have hb : stepStmt (Stmt.assign .int [] "stride_bn" (Op.ref .int [] "stride_bn"))
            (stx.setReg "stride_bk" .int [] (Tile.scalar (Int.ofNat sbk))) =
            some ((stx.setReg "stride_bk" .int [] (Tile.scalar (Int.ofNat sbk))).setReg "stride_bn" .int []
              (Tile.scalar (Int.ofNat sbn))) := by
          rw [stepStmt]; simp [evalOp_ref, hrx, s3, s2, s1, BlockState.setReg, hst0_regs, hArgs.hsbn]
        rw [stepStmts.cons_some ha, stepStmts.cons_some hb]; exact stepStmts.nil
      let s4 := (s3.setReg "stride_bk" .int [] (Tile.scalar (Int.ofNat sbk))).setReg "stride_bn" .int []
        (Tile.scalar (Int.ofNat sbn))
      have hS4 := hIf3_eval s3 rfl
      have hS4' : stepStmt (Stmt.ifThen (Op.constBool Bool.true)
          [Stmt.assign .int [] "stride_bk" (Op.ref .int [] "stride_bk"),
           Stmt.assign .int [] "stride_bn" (Op.ref .int [] "stride_bn")]) { s3 with mem := m } =
          some { s4 with mem := m } := hIf3_eval { s3 with mem := m } rfl
      have hIf4_eval : ∀ (stx : BlockState), stx.regs = s4.regs →
          stepStmt (Stmt.ifThen (Op.constBool Bool.true)
            [Stmt.assign .int [] "stride_cm" (Op.ref .int [] "stride_cm"),
             Stmt.assign .int [] "stride_cn" (Op.ref .int [] "stride_cn")]) stx =
          some ((stx.setReg "stride_cm" .int [] (Tile.scalar (Int.ofNat scm))).setReg "stride_cn" .int []
            (Tile.scalar (Int.ofNat scn))) := by
        intro stx hrx
        rw [stepStmt]; simp only [evalOp_constBool_l, Tile.scalar]
        have ha : stepStmt (Stmt.assign .int [] "stride_cm" (Op.ref .int [] "stride_cm")) stx =
            some (stx.setReg "stride_cm" .int [] (Tile.scalar (Int.ofNat scm))) := by
          rw [stepStmt]; simp [evalOp_ref, hrx, s4, s3, s2, s1, BlockState.setReg, hst0_regs, hArgs.hscm]
        have hb : stepStmt (Stmt.assign .int [] "stride_cn" (Op.ref .int [] "stride_cn"))
            (stx.setReg "stride_cm" .int [] (Tile.scalar (Int.ofNat scm))) =
            some ((stx.setReg "stride_cm" .int [] (Tile.scalar (Int.ofNat scm))).setReg "stride_cn" .int []
              (Tile.scalar (Int.ofNat scn))) := by
          rw [stepStmt]; simp [evalOp_ref, hrx, s4, s3, s2, s1, BlockState.setReg, hst0_regs, hArgs.hscn]
        rw [stepStmts.cons_some ha, stepStmts.cons_some hb]; exact stepStmts.nil
      let s5 := (s4.setReg "stride_cm" .int [] (Tile.scalar (Int.ofNat scm))).setReg "stride_cn" .int []
        (Tile.scalar (Int.ofNat scn))
      have hS5 := hIf4_eval s4 rfl
      have hS5' : stepStmt (Stmt.ifThen (Op.constBool Bool.true)
          [Stmt.assign .int [] "stride_cm" (Op.ref .int [] "stride_cm"),
           Stmt.assign .int [] "stride_cn" (Op.ref .int [] "stride_cn")]) { s4 with mem := m } =
          some { s5 with mem := m } := hIf4_eval { s4 with mem := m } rfl
      -- 6: num_pid_m
      let s6 := s5.setReg "num_pid_m" .int [] (Tile.scalar (Int.ofNat nM))
      have hReqBM : evalOp ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BM).castNatToInt
          (Op.constInt 0)).intRequire (Op.constNat BM).castNatToInt) s5 =
          some (Tile.scalar (Int.ofNat BM)) :=
        evalOp_intRequire_ne_zero _ s5 BM (by simp) hBM
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "num_pid_m" ((Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref .int [] "M")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BM).castNatToInt
               (Op.constInt 0)).intRequire (Op.constNat BM).castNatToInt))
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "M")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BM).castNatToInt
                 (Op.constInt 0)).intRequire (Op.constNat BM).castNatToInt))
             (Op.constInt 0)).boolToInt)) s5 m (Tile.scalar (Int.ofNat nM))
        (evalOp_int_cdiv_scalar _ _ s5 M BM
          (by simp [evalOp_ref, s5, s4, s3, s2, BlockState.setReg]) hReqBM hBM)
        (by simp [Op.SafeAt])
      -- 7: num_pid_n
      let s7 := s6.setReg "num_pid_n" .int [] (Tile.scalar (Int.ofNat nN))
      have hReqBN : evalOp ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BN).castNatToInt
          (Op.constInt 0)).intRequire (Op.constNat BN).castNatToInt) s6 =
          some (Tile.scalar (Int.ofNat BN)) :=
        evalOp_intRequire_ne_zero _ s6 BN (by simp) hBN
      have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "num_pid_n" ((Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref .int [] "N")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BN).castNatToInt
               (Op.constInt 0)).intRequire (Op.constNat BN).castNatToInt))
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "N")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BN).castNatToInt
                 (Op.constInt 0)).intRequire (Op.constNat BN).castNatToInt))
             (Op.constInt 0)).boolToInt)) s6 m (Tile.scalar (Int.ofNat nN))
        (evalOp_int_cdiv_scalar _ _ s6 N BN
          (by simp [evalOp_ref, s6, s5, s4, s3, s2, BlockState.setReg]) hReqBN hBN)
        (by simp [Op.SafeAt])
      -- 8: num_pid_in_group
      let s8 := s7.setReg "num_pid_in_group" .int [] (Tile.scalar (Int.ofNat npg))
      have ⟨hS8, hS8'⟩ := stepStmt_assign_pair "num_pid_in_group" ((Op.mul NumericDType.int Broadcast.nil (Op.constNat GM).castNatToInt
           (Op.ref .int [] "num_pid_n"))) s7 m (Tile.scalar (Int.ofNat npg)) (by
        simp [-Tile.scalar_eta, s7, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar, npg, nN])
        (by simp [Op.SafeAt])
      -- 9: group_id
      let s9 := s8.setReg "group_id" .int [] (Tile.scalar (Int.ofNat gid))
      have ⟨hS9, hS9'⟩ := stepStmt_assign_pair "group_id" ((Op.truncDiv Broadcast.nil (Op.ref .int [] "pid")
           ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
             (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))) s8 m (Tile.scalar (Int.ofNat gid))
        (evalOp_truncDiv_nat_scalar _ _ s8 pid npg
          (by simp [evalOp_ref, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg])
          (evalOp_intRequire_ne_zero _ s8 npg (by simp [evalOp_ref, s8, BlockState.setReg]) hnpgPos))
        (by simp [Op.SafeAt])
      -- 10: first_pid_m
      let s10 := s9.setReg "first_pid_m" .int [] (Tile.scalar (Int.ofNat fpm))
      have ⟨hS10, hS10'⟩ := stepStmt_assign_pair "first_pid_m" ((Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "group_id")
           (Op.constInt (Int.ofNat GM)))) s9 m (Tile.scalar (Int.ofNat fpm)) (by
        simp [-Tile.scalar_eta, s9, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar, fpm, gid])
        (by simp [Op.SafeAt])
      -- 11: group_size_m
      let s11 := s10.setReg "group_size_m" .int [] (Tile.scalar (Int.ofNat gsm))
      have ⟨hS11, hS11'⟩ := stepStmt_assign_pair "group_size_m" (((Op.lt ComparableDType.int Broadcast.nil
             (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
               (Op.ref .int [] "first_pid_m"))
             (Op.constNat GM).castNatToInt).where
           (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
             (Op.ref .int [] "first_pid_m"))
           (Op.constNat GM).castNatToInt)) s10 m (Tile.scalar (Int.ofNat gsm)) (by
        have hSub : evalOp (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
            (Op.ref .int [] "first_pid_m")) s10 = some (Tile.scalar (Int.ofNat (nM - fpm))) := by
          have hnM10 : evalOp (Op.ref .int [] "num_pid_m") s10 = some (Tile.scalar (Int.ofNat nM)) := by
            simp [evalOp_ref, s10, s9, s8, s7, s6, BlockState.setReg]
          have hfpm10 : evalOp (Op.ref .int [] "first_pid_m") s10 = some (Tile.scalar (Int.ofNat fpm)) := by
            simp [evalOp_ref, s10, BlockState.setReg]
          simp only [evalOp_sub, hnM10, hfpm10]
          apply congrArg some; apply Tile.ext; intro i; cases i
          simp only [Tile.bop, NumericDType.sub, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
          exact (Int.ofNat_sub (Nat.le_of_lt hfpmLt)).symm
        have hGM10 : evalOp (Op.constNat GM).castNatToInt s10 = some (Tile.scalar (Int.ofNat GM)) := by
          simp
        simp only [evalOp_where_l, evalOp_lt_l, hSub, hGM10, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro i; cases i
        simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, Broadcast.leftIndex,
          Broadcast.rightIndex, gsm, Int.ofNat_eq_natCast, Nat.cast_lt]
        by_cases hlt : nM - fpm < GM
        · simp [hlt, Nat.le_of_lt hlt]
        · by_cases heq : nM - fpm = GM
          · simp [heq]
          · simp [hlt, Nat.min_def, show ¬ (nM - fpm ≤ GM) by omega]) (by simp [Op.SafeAt])
      -- 12: pid_m
      let s12 := s11.setReg "pid_m" .int [] (Tile.scalar (Int.ofNat pm))
      have ⟨hS12, hS12'⟩ := stepStmt_assign_pair "pid_m" ((Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "first_pid_m")
           (Op.truncMod Broadcast.nil (Op.ref .int [] "pid")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
               (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m"))))) s11 m (Tile.scalar (Int.ofNat pm)) (by
        have hMod := evalOp_truncMod_nat_scalar (Op.ref .int [] "pid") _ s11 pid gsm
          (by simp [evalOp_ref, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg])
          (evalOp_intRequire_ne_zero (Op.ref .int [] "group_size_m") s11 gsm (by simp [evalOp_ref, s11, BlockState.setReg]) hgsmPos)
        have hfpm11 : evalOp (Op.ref .int [] "first_pid_m") s11 = some (Tile.scalar (Int.ofNat fpm)) := by
          simp [evalOp_ref, s11, s10, BlockState.setReg]
        simp only [evalOp_add_l, hfpm11, hMod, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro i; cases i
        simp only [Tile.bop, NumericDType.add, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
          pm, swizzleM1, fpm, gid, npg, gsm, nM, nN]; rfl) (by simp [Op.SafeAt])
      -- 13: pid_n
      let s13 := s12.setReg "pid_n" .int [] (Tile.scalar (Int.ofNat pn))
      have ⟨hS13, hS13'⟩ := stepStmt_assign_pair "pid_n" ((Op.truncDiv Broadcast.nil
           (Op.truncMod Broadcast.nil (Op.ref .int [] "pid")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
               (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
           ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
             (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m")))) s12 m (Tile.scalar (Int.ofNat pn))
        (evalOp_truncDiv_nat_scalar _ _ s12 (pid % npg) gsm
          (evalOp_truncMod_nat_scalar _ _ s12 pid npg
            (by simp [evalOp_ref, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg])
            (evalOp_intRequire_ne_zero _ s12 npg
              (by simp [evalOp_ref, s12, s11, s10, s9, s8, BlockState.setReg]) hnpgPos))
          (evalOp_intRequire_ne_zero _ s12 gsm (by simp [evalOp_ref, s12, s11, BlockState.setReg]) hgsmPos))
        (by simp [Op.SafeAt])
      -- 14: start_m
      let s14 := s13.setReg "start_m" .int [] (Tile.scalar (Int.ofNat (pm * BM)))
      have ⟨hS14, hS14'⟩ := stepStmt_assign_pair "start_m" ((Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m")
           (Op.constInt (Int.ofNat BM)))) s13 m (Tile.scalar (Int.ofNat (pm * BM))) (by
        simp [-Tile.scalar_eta, s13, s12, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar])
        (by simp [Op.SafeAt])
      -- 15: start_n
      let s15 := s14.setReg "start_n" .int [] (Tile.scalar (Int.ofNat (pn * BN)))
      have ⟨hS15, hS15'⟩ := stepStmt_assign_pair "start_n" ((Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n")
           (Op.constInt (Int.ofNat BN)))) s14 m (Tile.scalar (Int.ofNat (pn * BN))) (by
        simp [-Tile.scalar_eta, s14, s13, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar])
        (by simp [Op.SafeAt])
      -- 16: lanes_m
      let vLM : Tile .int [BM] := ⟨fun ⟨im, _⟩ => Int.ofNat im.val⟩
      let s16 := s15.setReg "lanes_m" .int [BM] vLM
      have ⟨hS16, hS16'⟩ := stepStmt_assign_pair "lanes_m" ((Op.arange BM).castNatToInt) s15 m vLM (by
        simp; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 17: lanes_n
      let vLN : Tile .int [BN] := ⟨fun ⟨jn, _⟩ => Int.ofNat jn.val⟩
      let s17 := s16.setReg "lanes_n" .int [BN] vLN
      have ⟨hS17, hS17'⟩ := stepStmt_assign_pair "lanes_n" ((Op.arange BN).castNatToInt) s16 m vLN (by
        simp; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 18: mask_m
      let vMM : Tile .bool [BM] := ⟨fun ⟨im, _⟩ => decide (pm * BM + im.val < M)⟩
      let s18 := s17.setReg "mask_m" .bool [BM] vMM
      have ⟨hS18, hS18'⟩ := stepStmt_assign_pair "mask_m" ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BM] "lanes_m")
           (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "M")
             (Op.ref .int [] "start_m")))) s17 m vMM (by
        have hLM17 : evalOp (Op.ref .int [BM] "lanes_m") s17 = some vLM := by
          simp [evalOp_ref, s17, s16, BlockState.setReg]
        have hM17 : evalOp (Op.ref .int [] "M") s17 = some (Tile.scalar (Int.ofNat M)) := by
          simp [evalOp_ref, s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, BlockState.setReg]
        have hSM17 : evalOp (Op.ref .int [] "start_m") s17 = some (Tile.scalar (Int.ofNat (pm * BM))) := by
          simp [evalOp_ref, s17, s16, s15, s14, BlockState.setReg]
        simp only [evalOp_lt_l, evalOp_sub, hLM17, hM17, hSM17, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u
        change decide ((im.val : Int) < (M : Int) - ((pm * BM : Nat) : Int)) = decide (pm * BM + im.val < M)
        rw [decide_eq_decide]; generalize pm * BM = baseM; constructor <;> intro h <;> omega) (by simp [Op.SafeAt])
      -- 19: mask_n
      let vMN : Tile .bool [BN] := ⟨fun ⟨jn, _⟩ => decide (pn * BN + jn.val < N)⟩
      let s19 := s18.setReg "mask_n" .bool [BN] vMN
      have ⟨hS19, hS19'⟩ := stepStmt_assign_pair "mask_n" ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BN] "lanes_n")
           (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "N")
             (Op.ref .int [] "start_n")))) s18 m vMN (by
        have hLN18 : evalOp (Op.ref .int [BN] "lanes_n") s18 = some vLN := by
          simp [evalOp_ref, s18, s17, BlockState.setReg]
        have hN18 : evalOp (Op.ref .int [] "N") s18 = some (Tile.scalar (Int.ofNat N)) := by
          simp [evalOp_ref, s18, s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, BlockState.setReg]
        have hSN18 : evalOp (Op.ref .int [] "start_n") s18 = some (Tile.scalar (Int.ofNat (pn * BN))) := by
          simp [evalOp_ref, s18, s17, s16, s15, BlockState.setReg]
        simp only [evalOp_lt_l, evalOp_sub, hLN18, hN18, hSN18, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u
        change decide ((jn.val : Int) < (N : Int) - ((pn * BN : Nat) : Int)) = decide (pn * BN + jn.val < N)
        rw [decide_eq_decide]; generalize pn * BN = baseN; constructor <;> intro h <;> omega) (by simp [Op.SafeAt])
      -- 20: offs_am
      let vOAM : Tile .int [BM] :=
        ⟨fun ⟨im, _⟩ => Int.ofNat (if pm * BM + im.val < M then pm * BM + im.val else 0)⟩
      let s20 := s19.setReg "offs_am" .int [BM] vOAM
      have ⟨hS20, hS20'⟩ := stepStmt_assign_pair "offs_am" ((Op.add NumericDType.int Broadcast.nil.consSame
           ((Op.ref .bool [BM] "mask_m").where
             ((Op.ref .int [] "start_m").broadcast [BM]) ((Op.constInt 0).broadcast [BM]))
           ((Op.ref .bool [BM] "mask_m").where (Op.ref .int [BM] "lanes_m")
             ((Op.constInt 0).broadcast [BM])))) s19 m vOAM (by
        have hMM19 : evalOp (Op.ref .bool [BM] "mask_m") s19 = some vMM := by
          simp [evalOp_ref, s19, s18, BlockState.setReg]
        have hSM19 : evalOp (Op.ref .int [] "start_m") s19 = some (Tile.scalar (Int.ofNat (pm * BM))) := by
          simp [evalOp_ref, s19, s18, s17, s16, s15, s14, BlockState.setReg]
        have hLM19 : evalOp (Op.ref .int [BM] "lanes_m") s19 = some vLM := by
          simp [evalOp_ref, s19, s18, s17, s16, BlockState.setReg]
        simp only [evalOp_add_l, evalOp_where_l, evalOp_broadcast, hMM19, hSM19, hLM19,
          evalOp_constInt_l, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u
        simp only [Tile.bop, Tile.select, NumericDType.add, Tile.scalar, vMM, vLM, vOAM,
          Broadcast.leftIndex, Broadcast.rightIndex]
        by_cases hlt : pm * BM + im.val < M <;> simp [hlt, Int.ofNat_eq_natCast]) (by simp [Op.SafeAt])
      -- 21: offs_bn
      let vOBN : Tile .int [BN] :=
        ⟨fun ⟨jn, _⟩ => Int.ofNat (if pn * BN + jn.val < N then pn * BN + jn.val else 0)⟩
      let s21 := s20.setReg "offs_bn" .int [BN] vOBN
      have ⟨hS21, hS21'⟩ := stepStmt_assign_pair "offs_bn" ((Op.add NumericDType.int Broadcast.nil.consSame
           ((Op.ref .bool [BN] "mask_n").where
             ((Op.ref .int [] "start_n").broadcast [BN]) ((Op.constInt 0).broadcast [BN]))
           ((Op.ref .bool [BN] "mask_n").where (Op.ref .int [BN] "lanes_n")
             ((Op.constInt 0).broadcast [BN])))) s20 m vOBN (by
        have hMN20 : evalOp (Op.ref .bool [BN] "mask_n") s20 = some vMN := by
          simp [evalOp_ref, s20, s19, BlockState.setReg]
        have hSN20 : evalOp (Op.ref .int [] "start_n") s20 = some (Tile.scalar (Int.ofNat (pn * BN))) := by
          simp [evalOp_ref, s20, s19, s18, s17, s16, s15, BlockState.setReg]
        have hLN20 : evalOp (Op.ref .int [BN] "lanes_n") s20 = some vLN := by
          simp [evalOp_ref, s20, s19, s18, s17, BlockState.setReg]
        simp only [evalOp_add_l, evalOp_where_l, evalOp_broadcast, hMN20, hSN20, hLN20,
          evalOp_constInt_l, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u
        simp only [Tile.bop, Tile.select, NumericDType.add, Tile.scalar, vMN, vLN, vOBN,
          Broadcast.leftIndex, Broadcast.rightIndex]
        by_cases hlt : pn * BN + jn.val < N <;> simp [hlt, Int.ofNat_eq_natCast]) (by simp [Op.SafeAt])
      -- 22: offs_k
      let vOK : Tile .int [BK] := ⟨fun ⟨ik, _⟩ => Int.ofNat ik.val⟩
      let s22 := s21.setReg "offs_k" .int [BK] vOK
      have ⟨hS22, hS22'⟩ := stepStmt_assign_pair "offs_k" ((Op.arange BK).castNatToInt) s21 m vOK (by
        simp; apply Tile.ext; intro ⟨ik, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 23: accumulator
      let vAcc0 : Tile .real [BM, BN] := ⟨fun _ => (0 : ℝ)⟩
      let s23 := s22.setReg "accumulator" .real [BM, BN] vAcc0
      have ⟨hS23, hS23'⟩ := stepStmt_assign_pair "accumulator" (Op.full [BM, BN] (Op.const 0)) s22 m
        vAcc0 (by simp; rfl) (by simp [Op.SafeAt])
      -- 24: blocks_k
      let s24 := s23.setReg "blocks_k" .int [] (Tile.scalar (Int.ofNat nK))
      have hReqBK : evalOp ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BK).castNatToInt
          (Op.constInt 0)).intRequire (Op.constNat BK).castNatToInt) s23 =
          some (Tile.scalar (Int.ofNat BK)) :=
        evalOp_intRequire_ne_zero _ s23 BK (by simp) hBK
      have ⟨hS24, hS24'⟩ := stepStmt_assign_pair "blocks_k" ((Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref .int [] "K")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BK).castNatToInt
               (Op.constInt 0)).intRequire (Op.constNat BK).castNatToInt))
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "K")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat BK).castNatToInt
                 (Op.constInt 0)).intRequire (Op.constNat BK).castNatToInt))
             (Op.constInt 0)).boolToInt)) s23 m (Tile.scalar (Int.ofNat nK))
        (evalOp_int_cdiv_scalar _ _ s23 K BK
          (by simp [evalOp_ref, s23, s22, s21, s20, s19, s18, s17, s16, s15, s14, s13, s12, s11,
            s10, s9, s8, s7, s6, s5, s4, s3, s2, BlockState.setReg]) hReqBK hBK)
        (by simp [Op.SafeAt])
      -- 25: K-loop
      let loopBody : List Stmt :=
        [Stmt.assign .int [] "base_k"
           (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k") (Op.constNat BK).castNatToInt),
         Stmt.assign .bool [BK] "mask_k"
           (Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "offs_k")
             (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "K") (Op.ref .int [] "base_k"))),
         Stmt.assign .int [BK] "safe_k"
           (Op.add NumericDType.int Broadcast.nil.consSame
             ((Op.ref .bool [BK] "mask_k").where
               ((Op.ref .int [] "base_k").broadcast [BK]) ((Op.constInt 0).broadcast [BK]))
             ((Op.ref .bool [BK] "mask_k").where (Op.ref .int [BK] "offs_k")
               ((Op.constInt 0).broadcast [BK]))),
         Stmt.assign .ptr [BM, BK] "a_ptrs"
           (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
             (Op.add NumericDType.int Broadcast.nil.consL.consR
               (Op.mul NumericDType.int Broadcast.scalarR
                 (Op.expandDim 1 (Op.ref .int [BM] "offs_am")) (Op.ref .int [] "stride_am"))
               (Op.mul NumericDType.int Broadcast.scalarR
                 (Op.expandDim 0 (Op.ref .int [BK] "safe_k")) (Op.ref .int [] "stride_ak"))).castIntToNat),
         Stmt.assign .ptr [BK, BN] "b_ptrs"
           (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
             (Op.add NumericDType.int Broadcast.nil.consL.consR
               (Op.mul NumericDType.int Broadcast.scalarR
                 (Op.expandDim 1 (Op.ref .int [BK] "safe_k")) (Op.ref .int [] "stride_bk"))
               (Op.mul NumericDType.int Broadcast.scalarR
                 (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")) (Op.ref .int [] "stride_bn"))).castIntToNat),
         Stmt.assign dtype.toTileDType [BM, BK] "a"
           (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
             (MaskOpt.maskOther
               (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                 (Op.expandDim 0 (Op.ref .bool [BK] "mask_k")))
               ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BM, BK]))),
         Stmt.assign dtype.toTileDType [BK, BN] "b"
           (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
             (MaskOpt.maskOther
               (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                 (Op.expandDim 1 (Op.ref .bool [BK] "mask_k")))
               ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BK, BN]))),
         Stmt.assign .real [BM, BN] "accumulator"
           (Op.dotAcc (batch := []) dtype dtype .real (Op.ref dtype.toTileDType [BM, BK] "a")
             (Op.ref dtype.toTileDType [BK, BN] "b") (Op.ref .real [BM, BN] "accumulator"))]
      let Inv (k : Nat) (stx : BlockState) : Prop :=
        stx.regs .int [] "K" = some (Tile.scalar (Int.ofNat K)) ∧
        stx.regs .int [] "stride_am" = some (Tile.scalar (Int.ofNat sam)) ∧
        stx.regs .int [] "stride_ak" = some (Tile.scalar (Int.ofNat sak)) ∧
        stx.regs .int [] "stride_bk" = some (Tile.scalar (Int.ofNat sbk)) ∧
        stx.regs .int [] "stride_bn" = some (Tile.scalar (Int.ofNat sbn)) ∧
        stx.regs .int [] "stride_cm" = some (Tile.scalar (Int.ofNat scm)) ∧
        stx.regs .int [] "stride_cn" = some (Tile.scalar (Int.ofNat scn)) ∧
        stx.regs .int [BM] "offs_am" = some vOAM ∧
        stx.regs .int [BN] "offs_bn" = some vOBN ∧
        stx.regs .int [BK] "offs_k" = some vOK ∧
        stx.regs .bool [BM] "mask_m" = some vMM ∧
        stx.regs .bool [BN] "mask_n" = some vMN ∧
        (∃ vAcc, stx.regs .real [BM, BN] "accumulator" = some vAcc)
      have hInv0 : Inv 0 s24 := by
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ⟨vAcc0, ?_⟩⟩ <;>
          simp [s24, s23, s22, s21, s20, s19, s18, s17, s16, s15, s14, s13, s12, s11, s10,
            s9, s8, s7, s6, s5, s4, s3, s2, BlockState.setReg]
      have hLoopStep : ∀ (k : Nat) (stx : BlockState), k < nK → Inv k stx →
          ∃ stx', stepStmts loopBody (stx.setReg "k" .int [] (Tile.scalar (Int.ofNat k))) = some stx' ∧
            stx'.mem = stx.mem ∧ Inv (k + 1) stx' ∧
            ∀ m', (∀ r o, readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM idx (r, o) →
              m' r o = stx.mem r o) →
              stepStmts loopBody ({ stx with mem := m' }.setReg "k" .int [] (Tile.scalar (Int.ofNat k))) =
                some { stx' with mem := m' } := by
        intro k stx _ hI
        rcases hI with ⟨hK_r, hsam_r, hsak_r, hsbk_r, hsbn_r, hscm_r, hscn_r, hOAM_r, hOBN_r,
          hOK_r, hMM_r, hMN_r, ⟨vAcc, hAcc_r⟩⟩
        let t0 := stx.setReg "k" .int [] (Tile.scalar (Int.ofNat k))
        -- b1: base_k
        let t1 := t0.setReg "base_k" .int [] (Tile.scalar (Int.ofNat (k * BK)))
        have hB1 := stepStmt_assign_forall "base_k" ((Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "k")
              (Op.constNat BK).castNatToInt)) t0 (Tile.scalar (Int.ofNat (k * BK)))
          (by simp [-Tile.scalar_eta, t0, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar])
          (by simp [Op.SafeAt])
        -- b2: mask_k
        let vMK : Tile .bool [BK] := ⟨fun ⟨ik, _⟩ => decide (k * BK + ik.val < K)⟩
        let t2 := t1.setReg "mask_k" .bool [BK] vMK
        have hB2 := stepStmt_assign_forall "mask_k" ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "offs_k")
              (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "K")
                (Op.ref .int [] "base_k")))) t1 vMK (by
          have hOK1 : evalOp (Op.ref .int [BK] "offs_k") t1 = some vOK := by
            simp [evalOp_ref, t1, t0, BlockState.setReg, hOK_r]
          have hK1 : evalOp (Op.ref .int [] "K") t1 = some (Tile.scalar (Int.ofNat K)) := by
            simp [evalOp_ref, t1, t0, BlockState.setReg, hK_r]
          have hBK1 : evalOp (Op.ref .int [] "base_k") t1 = some (Tile.scalar (Int.ofNat (k * BK))) := by
            simp [evalOp_ref, t1, BlockState.setReg]
          simp only [evalOp_lt_l, evalOp_sub, hOK1, hK1, hBK1, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, u⟩; cases u
          change decide ((ik.val : Int) < (K : Int) - ((k * BK : Nat) : Int)) = decide (k * BK + ik.val < K)
          rw [decide_eq_decide]; generalize k * BK = baseK; constructor <;> intro h <;> omega) (by simp [Op.SafeAt])
        -- b3: safe_k
        let vSK : Tile .int [BK] :=
          ⟨fun ⟨ik, _⟩ => Int.ofNat (if k * BK + ik.val < K then k * BK + ik.val else 0)⟩
        let t3 := t2.setReg "safe_k" .int [BK] vSK
        have hB3 := stepStmt_assign_forall "safe_k" ((Op.add NumericDType.int Broadcast.nil.consSame
              ((Op.ref .bool [BK] "mask_k").where
                ((Op.ref .int [] "base_k").broadcast [BK]) ((Op.constInt 0).broadcast [BK]))
              ((Op.ref .bool [BK] "mask_k").where (Op.ref .int [BK] "offs_k")
                ((Op.constInt 0).broadcast [BK])))) t2 vSK (by
          have hMK2 : evalOp (Op.ref .bool [BK] "mask_k") t2 = some vMK := by
            simp [evalOp_ref, t2, BlockState.setReg]
          have hBK2 : evalOp (Op.ref .int [] "base_k") t2 = some (Tile.scalar (Int.ofNat (k * BK))) := by
            simp [evalOp_ref, t2, t1, BlockState.setReg]
          have hOK2 : evalOp (Op.ref .int [BK] "offs_k") t2 = some vOK := by
            simp [evalOp_ref, t2, t1, t0, BlockState.setReg, hOK_r]
          simp only [evalOp_add_l, evalOp_where_l, evalOp_broadcast, hMK2, hBK2, hOK2,
            evalOp_constInt_l, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, u⟩; cases u
          simp only [Tile.bop, Tile.select, NumericDType.add, Tile.scalar, vMK, vOK, vSK,
            Broadcast.leftIndex, Broadcast.rightIndex]
          by_cases hlt : k * BK + ik.val < K <;> simp [hlt, Int.ofNat_eq_natCast]) (by simp [Op.SafeAt])
        -- b4: a_ptrs
        let vAP : Tile .ptr [BM, BK] :=
          ⟨fun ⟨im, ⟨ik, _⟩⟩ => (a_ptr,
            (if pm * BM + im.val < M then pm * BM + im.val else 0) * sam +
            (if k * BK + ik.val < K then k * BK + ik.val else 0) * sak)⟩
        let t4 := t3.setReg "a_ptrs" .ptr [BM, BK] vAP
        have hB4 := stepStmt_assign_forall "a_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
              (Op.add NumericDType.int Broadcast.nil.consL.consR
                (Op.mul NumericDType.int Broadcast.scalarR
                  (Op.expandDim 1 (Op.ref .int [BM] "offs_am")) (Op.ref .int [] "stride_am"))
                (Op.mul NumericDType.int Broadcast.scalarR
                  (Op.expandDim 0 (Op.ref .int [BK] "safe_k")) (Op.ref .int [] "stride_ak"))).castIntToNat)) t3 vAP (by
          have hOAM3 : evalOp (Op.ref .int [BM] "offs_am") t3 = some vOAM := by
            simp [evalOp_ref, t3, t2, t1, t0, BlockState.setReg, hOAM_r]
          have hsam3 : evalOp (Op.ref .int [] "stride_am") t3 = some (Tile.scalar (Int.ofNat sam)) := by
            simp [evalOp_ref, t3, t2, t1, t0, BlockState.setReg, hsam_r]
          have hSK3 : evalOp (Op.ref .int [BK] "safe_k") t3 = some vSK := by
            simp [evalOp_ref, t3, BlockState.setReg]
          have hsak3 : evalOp (Op.ref .int [] "stride_ak") t3 = some (Tile.scalar (Int.ofNat sak)) := by
            simp [evalOp_ref, t3, t2, t1, t0, BlockState.setReg, hsak_r]
          simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_castIntToNat_l, evalOp_add_l,
            evalOp_mul_l, evalOp_expandDim_1, evalOp_expandDim_0, hOAM3, hsam3, hSK3, hsak3,
            Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vOAM, vSK, vAP,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
          congr 1; simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]) (by simp [Op.SafeAt])
        -- b5: b_ptrs
        let vBP : Tile .ptr [BK, BN] :=
          ⟨fun ⟨ik, ⟨jn, _⟩⟩ => (b_ptr,
            (if k * BK + ik.val < K then k * BK + ik.val else 0) * sbk +
            (if pn * BN + jn.val < N then pn * BN + jn.val else 0) * sbn)⟩
        let t5 := t4.setReg "b_ptrs" .ptr [BK, BN] vBP
        have hB5 := stepStmt_assign_forall "b_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
              (Op.add NumericDType.int Broadcast.nil.consL.consR
                (Op.mul NumericDType.int Broadcast.scalarR
                  (Op.expandDim 1 (Op.ref .int [BK] "safe_k")) (Op.ref .int [] "stride_bk"))
                (Op.mul NumericDType.int Broadcast.scalarR
                  (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")) (Op.ref .int [] "stride_bn"))).castIntToNat)) t4 vBP (by
          have hSK4 : evalOp (Op.ref .int [BK] "safe_k") t4 = some vSK := by
            simp [evalOp_ref, t4, t3, BlockState.setReg]
          have hsbk4 : evalOp (Op.ref .int [] "stride_bk") t4 = some (Tile.scalar (Int.ofNat sbk)) := by
            simp [evalOp_ref, t4, t3, t2, t1, t0, BlockState.setReg, hsbk_r]
          have hOBN4 : evalOp (Op.ref .int [BN] "offs_bn") t4 = some vOBN := by
            simp [evalOp_ref, t4, t3, t2, t1, t0, BlockState.setReg, hOBN_r]
          have hsbn4 : evalOp (Op.ref .int [] "stride_bn") t4 = some (Tile.scalar (Int.ofNat sbn)) := by
            simp [evalOp_ref, t4, t3, t2, t1, t0, BlockState.setReg, hsbn_r]
          simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_castIntToNat_l, evalOp_add_l,
            evalOp_mul_l, evalOp_expandDim_1, evalOp_expandDim_0, hSK4, hsbk4, hOBN4, hsbn4,
            Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vSK, vOBN, vBP,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
          congr 1; simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]) (by simp [Op.SafeAt])
        -- b6: load a
        have hAP5 : evalOp (Op.ref .ptr [BM, BK] "a_ptrs") t5 = some vAP := by
          simp [evalOp_ref, t5, t4, BlockState.setReg]
        have hMKA5 : evalOp (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
            (Op.expandDim 0 (Op.ref .bool [BK] "mask_k"))) t5 =
            some ⟨fun ⟨_, ⟨ik, _⟩⟩ => decide (k * BK + ik.val < K)⟩ := by
          have hMK5 : evalOp (Op.ref .bool [BK] "mask_k") t5 = some vMK := by
            simp [evalOp_ref, t5, t4, t3, t2, BlockState.setReg]
          simp only [evalOp_remap_l, evalOp_expandDim_0, hMK5, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u; rfl
        obtain ⟨vA, hLoadA, hLoadAM⟩ := evalOp_load_ptr_maskOther_forall (dt := dtype.toTileDType)
          (Op.ref .ptr [BM, BK] "a_ptrs")
          (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
            (Op.expandDim 0 (Op.ref .bool [BK] "mask_k")))
          ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BM, BK]) .zero
          (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM idx) t5 vAP _ _
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          (safeAt_broadcast_castFloat_const dtype 0.0 [BM, BK] _ _)
          hAP5 hMKA5 (evalOp_broadcast_castFloat_const dtype 0.0 [BM, BK] t5)
          (by
            intro ⟨im, ⟨ik, u⟩⟩ hact; cases u
            have hlt : k * BK + ik.val < K := of_decide_eq_true hact
            exact Or.inl ⟨rfl, im, k * BK + ik.val, hlt, by simp [vAP, hlt, pm, nM, nN, pid]⟩)
        let t6 := t5.setReg "a" dtype.toTileDType [BM, BK] vA
        -- b7: load b
        have hBP6 : evalOp (Op.ref .ptr [BK, BN] "b_ptrs") t6 = some vBP := by
          simp [evalOp_ref, t6, t5, BlockState.setReg]
        have hMKB6 : evalOp (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
            (Op.expandDim 1 (Op.ref .bool [BK] "mask_k"))) t6 =
            some ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (k * BK + ik.val < K)⟩ := by
          have hMK6 : evalOp (Op.ref .bool [BK] "mask_k") t6 = some vMK := by
            simp [evalOp_ref, t6, t5, t4, t3, t2, BlockState.setReg]
          simp only [evalOp_remap_l, evalOp_expandDim_1, hMK6, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
        obtain ⟨vB, hLoadB, hLoadBM⟩ := evalOp_load_ptr_maskOther_forall (dt := dtype.toTileDType)
          (Op.ref .ptr [BK, BN] "b_ptrs")
          (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
            (Op.expandDim 1 (Op.ref .bool [BK] "mask_k")))
          ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BK, BN]) .zero
          (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM idx) t6 vBP _ _
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          (safeAt_broadcast_castFloat_const dtype 0.0 [BK, BN] _ _)
          hBP6 hMKB6 (evalOp_broadcast_castFloat_const dtype 0.0 [BK, BN] t6)
          (by
            intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
            have hlt : k * BK + ik.val < K := of_decide_eq_true hact
            exact Or.inr ⟨rfl, jn, k * BK + ik.val, hlt, by simp [vBP, hlt, pn, nM, nN, pid]⟩)
        let t7 := t6.setReg "b" dtype.toTileDType [BK, BN] vB
        -- b8: accumulator = dotAcc(a, b, accumulator)
        have hA7 : evalOp (Op.ref dtype.toTileDType [BM, BK] "a") t7 = some vA := by
          simp [evalOp_ref, t7, t6, BlockState.setReg]
        have hB7 : evalOp (Op.ref dtype.toTileDType [BK, BN] "b") t7 = some vB := by
          simp [evalOp_ref, t7, BlockState.setReg]
        have hAcc7 : evalOp (Op.ref .real [BM, BN] "accumulator") t7 = some vAcc := by
          simp [evalOp_ref, t7, t6, t5, t4, t3, t2, t1, t0, BlockState.setReg, hAcc_r]
        have hDot : ∃ vAcc', evalOp (Op.dotAcc (batch := []) dtype dtype .real
            (Op.ref dtype.toTileDType [BM, BK] "a") (Op.ref dtype.toTileDType [BK, BN] "b")
            (Op.ref .real [BM, BN] "accumulator")) t7 = some vAcc' :=
          evalOp_dotAcc_2d_some dtype dtype .real hA7 hB7 hAcc7
        obtain ⟨vAcc', hvAcc'⟩ := hDot
        let t8 := t7.setReg "accumulator" .real [BM, BN] vAcc'
        have hB8 := stepStmt_assign_forall "accumulator" ((Op.dotAcc (batch := []) dtype dtype .real (Op.ref dtype.toTileDType [BM, BK] "a")
              (Op.ref dtype.toTileDType [BK, BN] "b") (Op.ref .real [BM, BN] "accumulator"))) t7 vAcc' hvAcc'
          (by rw [safeAt_dotAcc]; simp [Op.SafeAt])
        have hInv' : Inv (k + 1) t8 := by
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ⟨vAcc', ?_⟩⟩ <;>
            simp [t8, t7, t6, t5, t4, t3, t2, t1, t0, BlockState.setReg,
              hK_r, hsam_r, hsak_r, hsbk_r, hsbn_r, hscm_r, hscn_r, hOAM_r, hOBN_r, hOK_r, hMM_r, hMN_r]
        refine ⟨t8, ?_, rfl, hInv', ?_⟩
        · have hB6 : stepStmt (Stmt.assign dtype.toTileDType [BM, BK] "a" (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.expandDim 0 (Op.ref .bool [BK] "mask_k")))
                ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BM, BK])))) t5 = some t6 := by
            rw [stepStmt]; simp [hLoadA, t6]
          have hB7s : stepStmt (Stmt.assign dtype.toTileDType [BK, BN] "b" (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.expandDim 1 (Op.ref .bool [BK] "mask_k")))
                ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BK, BN])))) t6 = some t7 := by
            rw [stepStmt]; simp [hLoadB, t7]
          rw [stepStmts.cons_some hB1.1, stepStmts.cons_some hB2.1]
          erw [stepStmts.cons_some hB3.1, stepStmts.cons_some hB4.1]
          rw [stepStmts.cons_some hB5.1]
          erw [stepStmts.cons_some hB6, stepStmts.cons_some hB7s]
          erw [stepStmts.cons_some hB8.1]; exact stepStmts.nil
        · intro m' hAg'
          have hB6' : stepStmt (Stmt.assign dtype.toTileDType [BM, BK] "a" (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.expandDim 0 (Op.ref .bool [BK] "mask_k")))
                ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BM, BK])))) { t5 with mem := m' } =
              some { t6 with mem := m' } := by
            rw [stepStmt]; simp [hLoadAM m' hAg', t6]; rfl
          have hB7' : stepStmt (Stmt.assign dtype.toTileDType [BK, BN] "b" (Op.load dtype.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.expandDim 1 (Op.ref .bool [BK] "mask_k")))
                ((Op.castFloat .real dtype (Op.const 0.0)).broadcast [BK, BN])))) { t6 with mem := m' } =
              some { t7 with mem := m' } := by
            rw [stepStmt]; simp [hLoadBM m' hAg', t7]; rfl
          have hT0m : ({ stx with mem := m' }.setReg "k" .int [] (Tile.scalar (Int.ofNat k))) =
              { t0 with mem := m' } := rfl
          rw [hT0m, stepStmts.cons_some (hB1.2 m'), stepStmts.cons_some (hB2.2 m')]
          erw [stepStmts.cons_some (hB3.2 m'), stepStmts.cons_some (hB4.2 m')]
          rw [stepStmts.cons_some (hB5.2 m')]
          erw [stepStmts.cons_some hB6', stepStmts.cons_some hB7']
          erw [stepStmts.cons_some (hB8.2 m')]; exact stepStmts.nil
      obtain ⟨sLoop, hLoop, hLoopMem, hLoopInv, hLoopM⟩ :=
        stepForRangeIntAux_readonly "k" loopBody
          (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM idx) Inv nK hLoopStep 0 s24
          (Nat.zero_le _) hInv0
      rcases hLoopInv with ⟨_, _, _, _, _, hscm_l, hscn_l, hOAM_l, hOBN_l, _, hMM_l, hMN_l, ⟨vAccF, hAcc_l⟩⟩
      have hLoopStmt : stepStmt (Stmt.forRangeInt "k" (Op.constInt (Int.ofNat 0))
          (Op.ref .int [] "blocks_k") (Op.constNat 1) loopBody) s24 = some sLoop := by
        rw [stepStmt]
        have hBK24 : evalOp (Op.ref .int [] "blocks_k") s24 = some (Tile.scalar (Int.ofNat nK)) := by
          simp [evalOp_ref, s24, BlockState.setReg]
        simp only [evalOp_constInt_l, evalOp_constNat, hBK24, Tile.scalar]
        exact hLoop
      have hLoopStmt' : stepStmt (Stmt.forRangeInt "k" (Op.constInt (Int.ofNat 0))
          (Op.ref .int [] "blocks_k") (Op.constNat 1) loopBody) { s24 with mem := m } =
          some { sLoop with mem := m } := by
        rw [stepStmt]
        have hBK24 : evalOp (Op.ref .int [] "blocks_k") { s24 with mem := m } =
            some (Tile.scalar (Int.ofNat nK)) := by
          simp [evalOp_ref, s24, BlockState.setReg]
        simp only [evalOp_constInt_l, evalOp_constNat, hBK24, Tile.scalar]
        exact hLoopM m (by
          simpa [s24, s23, s22, s21, s20, s19, s18, s17, s16, s15, s14, s13, s12, s11, s10,
            s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg] using hAgree)
      -- 26: c
      have hEvalC : ∃ vC, evalOp (Op.castFloat .real cDt
          (Op.withPrecision .real IndexComputePrecision.fp32 (Op.ref .real [BM, BN] "accumulator")))
          sLoop = some vC := by
        have hAccL : evalOp (Op.ref .real [BM, BN] "accumulator") sLoop = some vAccF := by
          simp [evalOp_ref, hAcc_l]
        rw [evalOp_castFloat, evalOp_withPrecision_real, hAccL]; exact ⟨_, rfl⟩
      obtain ⟨vC, hvC⟩ := hEvalC
      let s26 := sLoop.setReg "c" cDt.toTileDType [BM, BN] vC
      have ⟨hS26, hS26'⟩ := stepStmt_assign_pair "c" ((Op.castFloat .real cDt
           (Op.withPrecision .real IndexComputePrecision.fp32 (Op.ref .real [BM, BN] "accumulator")))) sLoop m vC hvC
        (by rw [safeAt_castFloat, safeAt_withPrecision]; simp [Op.SafeAt])
      -- 27: c_ptrs
      let vCP : Tile .ptr [BM, BN] :=
        ⟨fun ⟨im, ⟨jn, _⟩⟩ => (c_ptr,
          scm * (if pm * BM + im.val < M then pm * BM + im.val else 0) +
          scn * (if pn * BN + jn.val < N then pn * BN + jn.val else 0))⟩
      let s27 := s26.setReg "c_ptrs" .ptr [BM, BN] vCP
      have ⟨hS27, hS27'⟩ := stepStmt_assign_pair "c_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr)
           (Op.add NumericDType.int Broadcast.nil.consL.consR
             (Op.mul NumericDType.int Broadcast.scalarL (Op.ref .int [] "stride_cm")
               (Op.expandDim 1 (Op.ref .int [BM] "offs_am")))
             (Op.mul NumericDType.int Broadcast.scalarL (Op.ref .int [] "stride_cn")
               (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")))).castIntToNat)) s26 m vCP (by
        have hscm26 : evalOp (Op.ref .int [] "stride_cm") s26 = some (Tile.scalar (Int.ofNat scm)) := by
          simp [evalOp_ref, s26, BlockState.setReg, hscm_l]
        have hscn26 : evalOp (Op.ref .int [] "stride_cn") s26 = some (Tile.scalar (Int.ofNat scn)) := by
          simp [evalOp_ref, s26, BlockState.setReg, hscn_l]
        have hOAM26 : evalOp (Op.ref .int [BM] "offs_am") s26 = some vOAM := by
          simp [evalOp_ref, s26, BlockState.setReg, hOAM_l]
        have hOBN26 : evalOp (Op.ref .int [BN] "offs_bn") s26 = some vOBN := by
          simp [evalOp_ref, s26, BlockState.setReg, hOBN_l]
        simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_castIntToNat_l, evalOp_add_l,
          evalOp_mul_l, evalOp_expandDim_1, evalOp_expandDim_0, hscm26, hscn26, hOAM26, hOBN26,
          Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
        simp only [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vOAM, vOBN, vCP,
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
        congr 1; simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]) (by simp [Op.SafeAt])
      -- 28: c_mask
      let vCM : Tile .bool [BM, BN] :=
        ⟨fun ⟨im, ⟨jn, _⟩⟩ => decide (pm * BM + im.val < M) && decide (pn * BN + jn.val < N)⟩
      let s28 := s27.setReg "c_mask" .bool [BM, BN] vCM
      have ⟨hS28, hS28'⟩ := stepStmt_assign_pair "c_mask" ((Op.boolAnd Broadcast.nil.consL.consR
           (Op.expandDim 1 (Op.ref .bool [BM] "mask_m"))
           (Op.expandDim 0 (Op.ref .bool [BN] "mask_n")))) s27 m vCM (by
        have hMM27 : evalOp (Op.ref .bool [BM] "mask_m") s27 = some vMM := by
          simp [evalOp_ref, s27, s26, BlockState.setReg, hMM_l]
        have hMN27 : evalOp (Op.ref .bool [BN] "mask_n") s27 = some vMN := by
          simp [evalOp_ref, s27, s26, BlockState.setReg, hMN_l]
        simp only [evalOp_boolAnd_l, evalOp_expandDim_1, evalOp_expandDim_0, hMM27, hMN27,
          Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
        simp only [Tile.bop, vMM, vMN, vCM, Broadcast.leftIndex, Broadcast.rightIndex]; rfl)
        (by simp [Op.SafeAt])
      -- 29: store
      have hEvalVal : ∃ vStore, evalOp (Op.castFloat cDt dtype
          (Op.withPrecision cDt IndexComputePrecision.fp32 (Op.ref cDt.toTileDType [BM, BN] "c")))
          s28 = some vStore := by
        have hC28 : evalOp (Op.ref cDt.toTileDType [BM, BN] "c") s28 = some vC := by
          simp [evalOp_ref, s28, s27, s26, BlockState.setReg]
        simp [hC28]
      obtain ⟨vStore, hvStore⟩ := hEvalVal
      obtain ⟨F, F', hStore, hStore', hW, _, _, _, _, _, _, _, _, _, hEq⟩ :=
        stepStmt_store_ptr_mask_structural (dt := dtype.toTileDType)
          (Op.ref .ptr [BM, BN] "c_ptrs")
          (Op.castFloat cDt dtype
            (Op.withPrecision cDt IndexComputePrecision.fp32 (Op.ref cDt.toTileDType [BM, BN] "c")))
          (Op.ref .bool [BM, BN] "c_mask")
          (own c_ptr M N scm scn BM BN GM idx) s28 m vCP vStore vCM
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          (by simp [evalOp_ref, s28, s27, BlockState.setReg]) hvStore
          (by simp [evalOp_ref, s28, BlockState.setReg])
          (by
            intro ⟨im, ⟨jn, u⟩⟩ hact; cases u
            simp only [vCM, Bool.and_eq_true, decide_eq_true_eq] at hact
            refine ⟨rfl, im, jn, hact.1, hact.2, ?_⟩
            simp only [vCP, hact.1, hact.2, ite_true]
            rw [Nat.mul_comm scm, Nat.mul_comm scn])
          (by
            intro r o ⟨hr, im, jn, hm, hn, ho⟩
            refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, ?_, ?_⟩
            · simp [vCM, pm, pn, nM, nN, pid, hm, hn]
            · simp only [vCP, pm, pn, nM, nN, pid, hm, hn, ite_true]
              exact Prod.ext hr.symm (by rw [ho, Nat.mul_comm scm, Nat.mul_comm scn]))
      refine ⟨F, F', ?_, ?_, ?_, hEq⟩
      · rw [stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
            stepStmts.cons_some hS4, stepStmts.cons_some hS5, stepStmts.cons_some hS6,
            stepStmts.cons_some hS7, stepStmts.cons_some hS8, stepStmts.cons_some hS9,
            stepStmts.cons_some hS10, stepStmts.cons_some hS11, stepStmts.cons_some hS12,
            stepStmts.cons_some hS13, stepStmts.cons_some hS14, stepStmts.cons_some hS15,
            stepStmts.cons_some hS16, stepStmts.cons_some hS17, stepStmts.cons_some hS18,
            stepStmts.cons_some hS19, stepStmts.cons_some hS20, stepStmts.cons_some hS21,
            stepStmts.cons_some hS22, stepStmts.cons_some hS23, stepStmts.cons_some hS24,
            stepStmts.cons_some hLoopStmt]
        erw [stepStmts.cons_some hS26]
        rw [stepStmts.cons_some hS27, stepStmts.cons_some hS28]
        erw [stepStmts.cons_some hStore]
        exact stepStmts.nil
      · rw [stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
            stepStmts.cons_some hS4', stepStmts.cons_some hS5', stepStmts.cons_some hS6',
            stepStmts.cons_some hS7', stepStmts.cons_some hS8', stepStmts.cons_some hS9',
            stepStmts.cons_some hS10', stepStmts.cons_some hS11', stepStmts.cons_some hS12',
            stepStmts.cons_some hS13', stepStmts.cons_some hS14', stepStmts.cons_some hS15',
            stepStmts.cons_some hS16', stepStmts.cons_some hS17', stepStmts.cons_some hS18',
            stepStmts.cons_some hS19', stepStmts.cons_some hS20', stepStmts.cons_some hS21',
            stepStmts.cons_some hS22', stepStmts.cons_some hS23', stepStmts.cons_some hS24',
            stepStmts.cons_some hLoopStmt']
        erw [stepStmts.cons_some hS26']
        rw [stepStmts.cons_some hS27', stepStmts.cons_some hS28']
        erw [stepStmts.cons_some hStore']
        exact stepStmts.nil
      · intro r o hnot
        have h1 := hW r o hnot
        have h2 : s28.mem r o = st0.mem r o := by
          simp only [s28, s27, s26, hLoopMem, s24, s23, s22, s21, s20, s19, s18, s17, s16, s15,
            s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg]
        exact h2.symm.trans h1
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne ⟨r, o⟩
      ⟨_, im₁, jn₁, hm₁, hn₁, ho₁⟩ ⟨_, im₂, jn₂, hm₂, hn₂, ho₂⟩
    dsimp only at hm₁ hn₁ ho₁ hm₂ hn₂ ho₂
    have hrc := hLayout _ _ _ _ hm₁ hn₁ hm₂ hn₂ (ho₁.symm.trans ho₂)
    have hpm := (block_coord_inj im₁.isLt im₂.isLt hrc.1).1
    have hpn := (block_coord_inj jn₁.isLt jn₂.isLt hrc.2).1
    have hpid := swizzle1_inj hNN hGM (grid1_pid0_lt idx₁) (grid1_pid0_lt idx₂) hpm hpn
    exact hne (grid1_ext hpid)

/-- In-bounds write footprint for `triton_matmul`: every active write targets `c_ptr`
strictly below `stride2DExtent M N scm scn`. -/
theorem triton_matmul_foot_inBounds (c_ptr : RegionName)
    (M N scm scn BM BN GM : Nat)
    (hStrides : Valid2DStrides M N scm scn) :
    ∀ idx r o, own c_ptr M N scm scn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N scm scn := by
  intro idx r o ⟨hr, _, _, hm, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho]; exact hStrides.offset_lt hm hn⟩

/-- Full structural opaque-FP contract for `triton_matmul` directly on
`TritonMatmul.Repair.Source.rawKernel.toAlgKernel` (all `dtype`, both `.f8e4` and non-`.f8e4`). -/

theorem triton_matmul_structural (dtype : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn BM BN BK GM : Nat)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK) (hGM : 0 < GM)
    (hStrides : Valid2DStrides M N scm scn)
    (s : BlockState) (hArgs : RuntimeArgs s M N K sam sak sbk sbn scm scn) :
    GridStructural (rawKernel dtype a_ptr b_ptr c_ptr BM BN BK GM).toAlgKernel
      ⟨[cdiv M BM * cdiv N BN]⟩
      (own c_ptr M N scm scn BM BN GM) (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM) s ∧
    (∀ idx r o, own c_ptr M N scm scn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N scm scn) := by
  refine ⟨?_, triton_matmul_foot_inBounds c_ptr M N scm scn BM BN GM hStrides⟩
  have hLayout : Layout2DInjective M N scm scn := hStrides.toLayout
  by_cases hdt : dtype = FloatDType.f8e4
  · have hEq : (rawKernel dtype a_ptr b_ptr c_ptr BM BN BK GM).toAlgKernel =
        loweredKernel dtype .f8e4 a_ptr b_ptr c_ptr BM BN BK GM := by
      simp [rawKernel, hdt, loweredKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
      repeat (first | constructor | rfl)
    rw [hEq]
    exact loweredKernel_structural dtype .f8e4 a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
      BM BN BK GM hM hN hBM hBN hBK hGM hLayout s hArgs
  · have hEq : (rawKernel dtype a_ptr b_ptr c_ptr BM BN BK GM).toAlgKernel =
        loweredKernel dtype .fp16 a_ptr b_ptr c_ptr BM BN BK GM := by
      simp [rawKernel, hdt, loweredKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
      repeat (first | constructor | rfl)
    rw [hEq]
    exact loweredKernel_structural dtype .fp16 a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
      BM BN BK GM hM hN hBM hBN hBK hGM hLayout s hArgs

end Row1TritonMatmul

/-! ## Section 9: Row 9 — `int4_matmul` -/

namespace Row9Int4Matmul

open VeriTile.Bench.Repairs.Int4Matmul.KernelSource

/-- Per-program owned output footprint for `int4_matmul` (`SPLIT_K = 1`) over 2D grid
`[cdiv M BM * cdiv N BN, 1]`. -/
def own (c_ptr : RegionName) (M N scm scn BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN, 1]⟩) : WriteFootprint :=
  let pm := swizzleM1 (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  let pn := swizzleN (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  fun a =>
    a.1 = c_ptr ∧
    ∃ im : Fin BM, ∃ jn : Fin BN,
      pm * BM + im.val < M ∧ pn * BN + jn.val < N ∧
      a.2 = (pm * BM + im.val) * scm + (pn * BN + jn.val) * scn

/-- Tight per-program read domain for `int4_matmul` (`SPLIT_K = 1`): balanced binary `Or`-tree
over `a_ptr`, `b_ptr`, `bs_ptr`, and `bzp_ptr` restricted to tile `(pm, pn)` across `kc < K`. -/
def readDom (a_ptr b_ptr bs_ptr bzp_ptr : RegionName)
    (M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN, 1]⟩) : WriteFootprint :=
  let pm := swizzleM1 (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  let pn := swizzleN (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  fun a =>
    ((a.1 = a_ptr ∧
        ∃ im : Fin BM, ∃ kc : Nat, kc < K ∧
          a.2 = ((pm * BM + im.val) % M) * sam + kc * sak) ∨
     (a.1 = b_ptr ∧
        ∃ jn : Fin BN, ∃ kc : Nat, kc < K ∧
          a.2 = (kc / 8) * sbk + ((pn * BN + jn.val) % N) * sbn)) ∨
    ((a.1 = bs_ptr ∧
        ∃ jn : Fin BN, ∃ kc : Nat, kc < K ∧
          a.2 = (kc / gs) * sbsk + ((pn * BN + jn.val) % N) * sbsn) ∨
     (a.1 = bzp_ptr ∧
        ∃ jn : Fin BN, ∃ kc : Nat, kc < K ∧
          a.2 = (kc / gs) * sbzpk + (((pn * BN + jn.val) % N) / 8) * sbzpn))

/-- `int4_matmul`'s quoted `sourceKernel` projects cleanly through `toAlgorithm?` for all `SPLIT_K`. -/
theorem int4_matmul_toAlgorithm_ok (a_ptr b_ptr c_ptr bs_ptr bzp_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn sbsk sbsn sbzpk sbzpn gs BM BN BK GM SPLIT_K : Nat) :
    let ck := sourceKernel a_ptr b_ptr c_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn scm scn
      sbsk sbsn sbzpk sbzpn gs BM BN BK GM SPLIT_K
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  simp [sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]

/-- In-bounds write footprint for `int4_matmul` (`SPLIT_K = 1`): every active write targets `c_ptr`
strictly below `stride2DExtent M N scm scn`. -/
theorem int4_matmul_foot_inBounds (c_ptr : RegionName)
    (M N scm scn BM BN GM : Nat)
    (hStrides : Valid2DStrides M N scm scn) :
    ∀ idx r o, own c_ptr M N scm scn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N scm scn := by
  intro idx r o ⟨hr, _, _, hm, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho]; exact hStrides.offset_lt hm hn⟩

/-- Full structural opaque-FP contract for `int4_matmul` (`SPLIT_K = 1`) directly on
`Int4Matmul.KernelSource.sourceKernel.toAlgKernel`. -/

theorem int4_matmul_structural (a_ptr b_ptr c_ptr bs_ptr bzp_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn sbsk sbsn sbzpk sbzpn gs BM BN BK GM : Nat)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN)
    (hGM : 0 < GM) (hgs : 0 < gs) (hBK8 : 8 ∣ BK)
    (hStrides : Valid2DStrides M N scm scn) (s : BlockState) :
    GridStructural
      (sourceKernel a_ptr b_ptr c_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn scm scn
        sbsk sbsn sbzpk sbzpn gs BM BN BK GM 1).toAlgKernel
      ⟨[cdiv M BM * cdiv N BN, 1]⟩
      (own c_ptr M N scm scn BM BN GM)
      (readDom a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM)
      s ∧
    (∀ idx r o, own c_ptr M N scm scn BM BN GM idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N scm scn) := by
  refine ⟨?_, int4_matmul_foot_inBounds c_ptr M N scm scn BM BN GM hStrides⟩
  have hLayout : Layout2DInjective M N scm scn := hStrides.toLayout
  have hNN : 0 < cdiv N BN := cdiv_pos hN hBN
  have hNM : 0 < cdiv M BM := cdiv_pos hM hBM
  obtain ⟨qK, hqK⟩ := hBK8
  have hStepB : (BK * 1 * sbk) / 8 = qK * sbk := by
    rw [hqK, Nat.mul_one, Nat.mul_assoc]
    exact Nat.mul_div_right (qK * sbk) (by omega)
  apply GridStructural.ofProgram
  · intro st idx _ _
    set st0 := st.withGridIndex idx
    set pid := idx.toPids 0
    have hpidLt : pid < cdiv M BM * cdiv N BN := grid2_pid0_lt idx
    have hpid1 : idx.toPids 1 = 0 := Nat.lt_one_iff.mp (grid2_pid1_lt idx)
    have hst0_p0 : st0.pids 0 = pid :=
      BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_succ 1⟩
    have hst0_p1 : st0.pids 1 = 0 := by
      have h1 := BlockState.withGridIndex_pids_in_rank st idx ⟨1, Nat.lt_succ_self 1⟩
      have h2 : (idx ⟨1, Nat.lt_succ_self 1⟩).val = idx.toPids 1 := by
        simp [GridIndex.toPids]
      exact h1.trans (h2.trans hpid1)
    let nM := cdiv M BM
    let nN := cdiv N BN
    let nK := cdiv K BK
    let npg := GM * nN
    let gid := pid / npg
    let fpm := gid * GM
    let gsm := min (nM - fpm) GM
    let pm := swizzleM1 nM nN GM pid
    let pn := swizzleN nM nN GM pid
    obtain ⟨hnpgPos, hfpmLt, hgsmPos, _⟩ := swizzle_group_bounds hNN hGM hpidLt
    have hfpmLe : fpm ≤ nM := Nat.le_of_lt hfpmLt
    let ck := sourceKernel a_ptr b_ptr c_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn scm scn
      sbsk sbsn sbzpk sbzpn gs BM BN BK GM 1
    change ProgramStructural ck.toAlgKernel
      (own c_ptr M N scm scn BM BN GM idx)
      (readDom a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM idx)
      st0
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM idx (r, o) →
          m r o = st0.mem r o) →
        ∃ F F', exec ck.toAlgKernel st0 = some F ∧
          exec ck.toAlgKernel { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own c_ptr M N scm scn BM BN GM idx) st0 F ∧
          ∀ r o, own c_ptr M N scm scn BM BN GM idx (r, o) → F'.mem r o = F.mem r o := by
      intro m hAgree
      unfold exec ck sourceKernel
      simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
      -- 1: pid
      let s1 := st0.setReg "pid" .nat [] (Tile.scalar pid)
      have ⟨hS1, hS1'⟩ := stepStmt_assign_pair "pid" (Op.programId 0) st0 m (Tile.scalar pid)
        (by simp [hst0_p0]) (by simp [Op.SafeAt])
      -- 2: pid_sp_k
      let s2 := s1.setReg "pid_sp_k" .nat [] (Tile.scalar 0)
      have ⟨hS2, hS2'⟩ := stepStmt_assign_pair "pid_sp_k" (Op.programId 1) s1 m (Tile.scalar 0)
        (by simp [s1, BlockState.setReg, hst0_p1]) (by simp [Op.SafeAt])
      -- 3: num_pid_m
      let s3 := s2.setReg "num_pid_m" .nat [] (Tile.scalar nM)
      have ⟨hS3, hS3'⟩ := stepStmt_assign_pair "num_pid_m" (Op.div NumericDType.nat Broadcast.nil (Op.sub NumericDType.nat Broadcast.nil (Op.add NumericDType.nat Broadcast.nil (Op.constNat M) (Op.constNat BM)) (Op.constNat 1)) (Op.constNat BM)) s2 m (Tile.scalar nM) (by
        simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.div, Tile.scalar, nM, cdiv])
        (by simp [Op.SafeAt])
      -- 4: num_pid_n
      let s4 := s3.setReg "num_pid_n" .nat [] (Tile.scalar nN)
      have ⟨hS4, hS4'⟩ := stepStmt_assign_pair "num_pid_n" (Op.div NumericDType.nat Broadcast.nil (Op.sub NumericDType.nat Broadcast.nil (Op.add NumericDType.nat Broadcast.nil (Op.constNat N) (Op.constNat BN)) (Op.constNat 1)) (Op.constNat BN)) s3 m (Tile.scalar nN) (by
        simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.div, Tile.scalar, nN, cdiv])
        (by simp [Op.SafeAt])
      -- 5: num_pid_k
      let s5 := s4.setReg "num_pid_k" .nat [] (Tile.scalar nK)
      have ⟨hS5, hS5'⟩ := stepStmt_assign_pair "num_pid_k" (Op.div NumericDType.nat Broadcast.nil (Op.sub NumericDType.nat Broadcast.nil (Op.add NumericDType.nat Broadcast.nil (Op.constNat K) (Op.constNat BK)) (Op.constNat 1)) (Op.constNat BK)) s4 m (Tile.scalar nK) (by
        simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.div, Tile.scalar, nK, cdiv])
        (by simp [Op.SafeAt])
      -- 6: num_pid_in_group
      let s6 := s5.setReg "num_pid_in_group" .nat [] (Tile.scalar npg)
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "num_pid_in_group" (Op.mul NumericDType.nat Broadcast.nil (Op.constNat GM) (Op.ref TileDType.nat [] "num_pid_n")) s5 m (Tile.scalar npg) (by
        simp [-Tile.scalar_eta, s5, s4, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar, npg, nN])
        (by simp [Op.SafeAt])
      -- 7: group_id
      let s7 := s6.setReg "group_id" .nat [] (Tile.scalar gid)
      have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "group_id" (Op.floorDiv IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid") ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_in_group") (Op.constNat 0)).natRequire (Op.ref TileDType.nat [] "num_pid_in_group"))) s6 m (Tile.scalar gid) (by
        have hpid6 : evalOp (Op.ref .nat [] "pid") s6 = some (Tile.scalar pid) := by
          simp [evalOp_ref, s6, s5, s4, s3, s2, s1, BlockState.setReg]
        have hnpg6 := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_pid_in_group") s6 npg
          (by simp [evalOp_ref, s6, BlockState.setReg]) hnpgPos
        simp only [evalOp_floorDiv_l, hpid6, hnpg6, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro i; cases i; rfl) (by simp [Op.SafeAt])
      -- 8: first_pid_m
      let s8 := s7.setReg "first_pid_m" .nat [] (Tile.scalar fpm)
      have ⟨hS8, hS8'⟩ := stepStmt_assign_pair "first_pid_m" (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "group_id") (Op.constNat GM)) s7 m (Tile.scalar fpm) (by
        simp [-Tile.scalar_eta, s7, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar, fpm, gid])
        (by simp [Op.SafeAt])
      -- 9: group_size_m
      let s9 := s8.setReg "group_size_m" .nat [] (Tile.scalar gsm)
      have ⟨hS9, hS9'⟩ := stepStmt_assign_pair "group_size_m" ((Op.lt ComparableDType.nat Broadcast.nil ((Op.ge ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_m") (Op.ref TileDType.nat [] "first_pid_m")).natRequire (Op.sub NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_m") (Op.ref TileDType.nat [] "first_pid_m"))) (Op.constNat GM)).where ((Op.ge ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_m") (Op.ref TileDType.nat [] "first_pid_m")).natRequire (Op.sub NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_m") (Op.ref TileDType.nat [] "first_pid_m"))) (Op.constNat GM)) s8 m (Tile.scalar gsm) (by
        have hSub := evalOp_natRequire_ge (Op.ref .nat [] "num_pid_m") (Op.ref .nat [] "first_pid_m")
          s8 nM fpm
          (by simp [evalOp_ref, s8, s7, s6, s5, s4, s3, BlockState.setReg])
          (by simp [evalOp_ref, s8, BlockState.setReg]) hfpmLe
        simp only [evalOp_where_l, evalOp_lt_l, hSub, evalOp_constNat, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro i; cases i
        simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, gsm,
          Broadcast.leftIndex, Broadcast.rightIndex, Nat.min_def]
        by_cases hlt : nM - fpm < GM
        · simp [hlt, Nat.le_of_lt hlt]
        · by_cases heq : nM - fpm = GM
          · simp [heq]
          · simp [hlt, show ¬ (nM - fpm ≤ GM) by omega]) (by simp [Op.SafeAt])
      -- 10: pid_m
      let s10 := s9.setReg "pid_m" .nat [] (Tile.scalar pm)
      have ⟨hS10, hS10'⟩ := stepStmt_assign_pair "pid_m" (Op.add NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "first_pid_m") (Op.mod IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid") ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "group_size_m") (Op.constNat 0)).natRequire (Op.ref TileDType.nat [] "group_size_m")))) s9 m (Tile.scalar pm) (by
        have hfpm9 : evalOp (Op.ref .nat [] "first_pid_m") s9 = some (Tile.scalar fpm) := by
          simp [evalOp_ref, s9, s8, BlockState.setReg]
        have hpid9 : evalOp (Op.ref .nat [] "pid") s9 = some (Tile.scalar pid) := by
          simp [evalOp_ref, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg]
        have hgsm9 := evalOp_natRequire_ne_zero (Op.ref .nat [] "group_size_m") s9 gsm
          (by simp [evalOp_ref, s9, BlockState.setReg]) hgsmPos
        simp only [evalOp_add_l, evalOp_mod_l, hfpm9, hpid9, hgsm9, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro i; cases i; rfl) (by simp [Op.SafeAt])
      -- 11: pid_n
      let s11 := s10.setReg "pid_n" .nat [] (Tile.scalar pn)
      have ⟨hS11, hS11'⟩ := stepStmt_assign_pair "pid_n" (Op.floorDiv IntegralDType.nat Broadcast.nil (Op.mod IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid") ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_in_group") (Op.constNat 0)).natRequire (Op.ref TileDType.nat [] "num_pid_in_group"))) ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "group_size_m") (Op.constNat 0)).natRequire (Op.ref TileDType.nat [] "group_size_m"))) s10 m (Tile.scalar pn) (by
        have hpid10 : evalOp (Op.ref .nat [] "pid") s10 = some (Tile.scalar pid) := by
          simp [evalOp_ref, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg]
        have hnpg10 := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_pid_in_group") s10 npg
          (by simp [evalOp_ref, s10, s9, s8, s7, s6, BlockState.setReg]) hnpgPos
        have hgsm10 := evalOp_natRequire_ne_zero (Op.ref .nat [] "group_size_m") s10 gsm
          (by simp [evalOp_ref, s10, s9, BlockState.setReg]) hgsmPos
        simp only [evalOp_floorDiv_l, evalOp_mod_l, hpid10, hnpg10, hgsm10, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro i; cases i; rfl) (by simp [Op.SafeAt])
      -- 12: offs_am
      let vOAM : Tile .nat [BM] := ⟨fun ⟨im, _⟩ => (pm * BM + im.val) % M⟩
      let s12 := s11.setReg "offs_am" .nat [BM] vOAM
      have ⟨hS12, hS12'⟩ := stepStmt_assign_pair "offs_am" (Op.mod IntegralDType.nat Broadcast.scalarR (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_m") (Op.constNat BM)) (Op.arange BM)) ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat M) (Op.constNat 0)).natRequire (Op.constNat M))) s11 m vOAM (by
        have hpm11 : evalOp (Op.ref .nat [] "pid_m") s11 = some (Tile.scalar pm) := by
          simp [evalOp_ref, s11, s10, BlockState.setReg]
        have hReqM := evalOp_natRequire_ne_zero (Op.constNat M) s11 M (evalOp_constNat _ _) hM
        simp only [evalOp_mod_l, evalOp_add_l, evalOp_mul_l, hpm11, hReqM, evalOp_constNat,
          evalOp_arange, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 13: offs_bn
      let vOBN : Tile .nat [BN] := ⟨fun ⟨jn, _⟩ => (pn * BN + jn.val) % N⟩
      let s13 := s12.setReg "offs_bn" .nat [BN] vOBN
      have ⟨hS13, hS13'⟩ := stepStmt_assign_pair "offs_bn" (Op.mod IntegralDType.nat Broadcast.scalarR (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_n") (Op.constNat BN)) (Op.arange BN)) ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat N) (Op.constNat 0)).natRequire (Op.constNat N))) s12 m vOBN (by
        have hpn12 : evalOp (Op.ref .nat [] "pid_n") s12 = some (Tile.scalar pn) := by
          simp [evalOp_ref, s12, s11, BlockState.setReg]
        have hReqN := evalOp_natRequire_ne_zero (Op.constNat N) s12 N (evalOp_constNat _ _) hN
        simp only [evalOp_mod_l, evalOp_add_l, evalOp_mul_l, hpn12, hReqN, evalOp_constNat,
          evalOp_arange, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 14: offs_k
      let vOK : Tile .nat [BK] := ⟨fun ⟨ik, _⟩ => ik.val⟩
      let s14 := s13.setReg "offs_k" .nat [BK] vOK
      have ⟨hS14, hS14'⟩ := stepStmt_assign_pair "offs_k" (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_sp_k") (Op.constNat BK)) (Op.arange BK)) s13 m vOK (by
        have hsp13 : evalOp (Op.ref .nat [] "pid_sp_k") s13 = some (Tile.scalar 0) := by
          simp [evalOp_ref, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, BlockState.setReg]
        simp only [evalOp_add_l, evalOp_mul_l, hsp13, evalOp_constNat, evalOp_arange, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, u⟩; cases u
        simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vOK,
          Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
      -- 15: a_ptrs
      let mkAP (k : Nat) : Tile .ptr [BM, BK] :=
        ⟨fun ⟨im, ⟨ik, _⟩⟩ => (a_ptr, ((pm * BM + im.val) % M) * sam + (ik.val + k * BK) * sak)⟩
      let s15 := s14.setReg "a_ptrs" .ptr [BM, BK] (mkAP 0)
      have ⟨hS15, hS15'⟩ := stepStmt_assign_pair "a_ptrs" (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr) (Op.add NumericDType.nat Broadcast.nil.consL.consR (Op.mul NumericDType.nat Broadcast.scalarR (Op.expandDim (shape := [BM]) 1 (Op.ref TileDType.nat [BM] "offs_am")) (Op.constNat sam)) (Op.mul NumericDType.nat Broadcast.scalarR (Op.expandDim (shape := [BK]) 0 (Op.ref TileDType.nat [BK] "offs_k")) (Op.constNat sak)))) s14 m (mkAP 0) (by
        have hOAM14 : evalOp (Op.ref .nat [BM] "offs_am") s14 = some vOAM := by
          simp [evalOp_ref, s14, s13, s12, BlockState.setReg]
        have hOK14 : evalOp (Op.ref .nat [BK] "offs_k") s14 = some vOK := by
          simp [evalOp_ref, s14, BlockState.setReg]
        simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
          evalOp_expandDim_1, evalOp_expandDim_0, hOAM14, hOK14, evalOp_constNat, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
        simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vOAM, vOK, mkAP,
          Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
      -- 16: b_ptrs
      let mkBP (k : Nat) : Tile .ptr [BK, BN] :=
        ⟨fun ⟨ik, ⟨jn, _⟩⟩ => (b_ptr, ((ik.val + k * BK) / 8) * sbk + ((pn * BN + jn.val) % N) * sbn)⟩
      let s16 := s15.setReg "b_ptrs" .ptr [BK, BN] (mkBP 0)
      have ⟨hS16, hS16'⟩ := stepStmt_assign_pair "b_ptrs" (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr) (Op.add NumericDType.nat Broadcast.nil.consL.consR (Op.mul NumericDType.nat Broadcast.scalarR (Op.tritonDiv IntegralDType.nat Broadcast.scalarR (Op.expandDim (shape := [BK]) 1 (Op.ref TileDType.nat [BK] "offs_k")) (Op.constNat 8)) (Op.constNat sbk)) (Op.mul NumericDType.nat Broadcast.scalarR (Op.expandDim (shape := [BN]) 0 (Op.ref TileDType.nat [BN] "offs_bn")) (Op.constNat sbn)))) s15 m (mkBP 0) (by
        have hOK15 : evalOp (Op.ref .nat [BK] "offs_k") s15 = some vOK := by
          simp [evalOp_ref, s15, s14, BlockState.setReg]
        have hOBN15 : evalOp (Op.ref .nat [BN] "offs_bn") s15 = some vOBN := by
          simp [evalOp_ref, s15, s14, s13, BlockState.setReg]
        simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
          evalOp_floorDiv_l, evalOp_expandDim_1, evalOp_expandDim_0, hOK15, hOBN15,
          evalOp_constNat, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
        simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, IntegralDType.floorDiv, Tile.scalar,
          vOK, vOBN, mkBP, Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
      -- 17: accumulator
      let vAcc0 : Tile .real [BM, BN] := ⟨fun _ => (0 : ℝ)⟩
      let s17 := s16.setReg "accumulator" .real [BM, BN] vAcc0
      have ⟨hS17, hS17'⟩ := stepStmt_assign_pair "accumulator" (Op.full [BM, BN] (Op.const 0)) s16 m
        vAcc0 (by simp; rfl) (by simp [Op.SafeAt])
      -- 18: K-loop
      let loopBody : List Stmt :=
        [Stmt.assign .ptr [BK, BN] "bs_ptrs"
           (Op.ptrAdd Broadcast.scalarL (Op.ptrBase bs_ptr)
             (Op.add NumericDType.nat Broadcast.nil.consL.consR
               (Op.mul NumericDType.nat Broadcast.scalarR
                 (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                   (Op.add NumericDType.nat Broadcast.scalarR
                     (Op.expandDim 1 (Op.ref .nat [BK] "offs_k"))
                     (Op.mul NumericDType.nat Broadcast.nil
                       (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                       (Op.constNat 1)))
                   ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat gs) (Op.constNat 0)).natRequire
                     (Op.constNat gs)))
                 (Op.constNat sbsk))
               (Op.mul NumericDType.nat Broadcast.scalarR
                 (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat sbsn)))),
         Stmt.assign .ptr [BK, BN] "bzp_ptrs"
           (Op.ptrAdd Broadcast.scalarL (Op.ptrBase bzp_ptr)
             (Op.add NumericDType.nat Broadcast.nil.consL.consR
               (Op.mul NumericDType.nat Broadcast.scalarR
                 (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                   (Op.add NumericDType.nat Broadcast.scalarR
                     (Op.expandDim 1 (Op.ref .nat [BK] "offs_k"))
                     (Op.mul NumericDType.nat Broadcast.nil
                       (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                       (Op.constNat 1)))
                   ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat gs) (Op.constNat 0)).natRequire
                     (Op.constNat gs)))
                 (Op.constNat sbzpk))
               (Op.mul NumericDType.nat Broadcast.scalarR
                 (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                   (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat 8))
                 (Op.constNat sbzpn)))),
         Stmt.assign .nat [BK, 1] "b_shift_bits"
           (Op.mul NumericDType.nat Broadcast.scalarR
             (Op.tritonMod IntegralDType.nat Broadcast.scalarR
               (Op.expandDim 1 (Op.ref .nat [BK] "offs_k")) (Op.constNat 8))
             (Op.constNat 4)),
         Stmt.assign .nat [1, BN] "bzp_shift_bits"
           (Op.mul NumericDType.nat Broadcast.scalarR
             (Op.tritonMod IntegralDType.nat Broadcast.scalarR
               (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat 8))
             (Op.constNat 4)),
         Stmt.assign .bool [BK] "k_mask"
           (Op.lt ComparableDType.nat Broadcast.scalarR
             (Op.add NumericDType.nat Broadcast.scalarR (Op.ref .nat [BK] "offs_k")
               (Op.mul NumericDType.nat Broadcast.nil
                 (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                 (Op.constNat 1)))
             (Op.constNat K)),
         Stmt.assign .real [BM, BK] "a"
           (Op.load .real (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
             (MaskOpt.maskOther
               (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                 (Op.expandDim 0 (Op.ref .bool [BK] "k_mask")))
               ((Op.const 0).broadcast [BM, BK]))),
         Stmt.assign .int [BK, BN] "b"
           (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
             (MaskOpt.maskOther
               (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                 (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
               ((Op.constInt 0).broadcast [BK, BN]))),
         Stmt.assign .real [BK, BN] "bs"
           (Op.load .real (MemAccess.ptr (Op.ref .ptr [BK, BN] "bs_ptrs"))
             (MaskOpt.maskOther
               (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                 (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
               ((Op.const 0).broadcast [BK, BN]))),
         Stmt.assign .int [BK, BN] "bzp"
           (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "bzp_ptrs"))
             (MaskOpt.maskOther
               (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                 (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
               ((Op.constInt 0).broadcast [BK, BN]))),
         Stmt.assign .int [BK, BN] "int_b"
           (Op.unsignedToInt 32
             (Op.bitAnd Broadcast.scalarR
               (Op.intToUnsigned 32
                 (Op.intShiftRight Broadcast.nil.consR.consSame (Op.ref .int [BK, BN] "b")
                   ((Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [BK, 1] "b_shift_bits")
                     (Op.constNat 32)).natRequire (Op.ref .nat [BK, 1] "b_shift_bits"))))
               (Op.intToUnsigned 32 (Op.constInt 15)))),
         Stmt.assign .int [BK, BN] "int_bzp"
           (Op.unsignedToInt 32
             (Op.bitAnd Broadcast.scalarR
               (Op.intToUnsigned 32
                 (Op.intShiftRight Broadcast.nil.consSame.consR (Op.ref .int [BK, BN] "bzp")
                   ((Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [1, BN] "bzp_shift_bits")
                     (Op.constNat 32)).natRequire (Op.ref .nat [1, BN] "bzp_shift_bits"))))
               (Op.intToUnsigned 32 (Op.constInt 15)))),
         Stmt.assign .real [BK, BN] "b"
           (Op.castFloat .real .real
             (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
               (Op.sub NumericDType.int Broadcast.nil.consSame.consSame
                 (Op.ref .int [BK, BN] "int_b") (Op.ref .int [BK, BN] "int_bzp")).intToReal
               (Op.ref .real [BK, BN] "bs"))),
         Stmt.assign .real [BM, BN] "accumulator"
           (Op.add NumericDType.real Broadcast.nil.consSame.consSame (Op.ref .real [BM, BN] "accumulator")
             ((Op.ref .real [BM, BK] "a").dot (batch := [])
               (Op.castFloat .real .real (Op.ref .real [BK, BN] "b")))),
         Stmt.assign .ptr [BM, BK] "a_ptrs"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptrs")
             (Op.mul NumericDType.nat Broadcast.nil
               (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1)) (Op.constNat sak))),
         Stmt.assign .ptr [BK, BN] "b_ptrs"
           (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptrs")
             (Op.tritonDiv IntegralDType.nat Broadcast.nil
               (Op.mul NumericDType.nat Broadcast.nil
                 (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1)) (Op.constNat sbk))
               (Op.constNat 8)))]
      let Inv (k : Nat) (stx : BlockState) : Prop :=
        stx.regs .nat [] "pid_m" = some (Tile.scalar pm) ∧
        stx.regs .nat [] "pid_n" = some (Tile.scalar pn) ∧
        stx.regs .nat [BN] "offs_bn" = some vOBN ∧
        stx.regs .nat [BK] "offs_k" = some vOK ∧
        stx.regs .ptr [BM, BK] "a_ptrs" = some (mkAP k) ∧
        stx.regs .ptr [BK, BN] "b_ptrs" = some (mkBP k) ∧
        (∃ vAcc, stx.regs .real [BM, BN] "accumulator" = some vAcc)
      have hInv0 : Inv 0 s17 := by
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ⟨vAcc0, ?_⟩⟩ <;>
          simp [s17, s16, s15, s14, s13, s12, s11, s10, BlockState.setReg]
      have hLoopStep : ∀ (k : Nat) (stx : BlockState), k < nK → Inv k stx →
          ∃ stx', stepStmts loopBody (stx.setReg "k" .nat [] (Tile.scalar k)) = some stx' ∧
            stx'.mem = stx.mem ∧ Inv (k + 1) stx' ∧
            ∀ m', (∀ r o, readDom a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM idx (r, o) →
              m' r o = stx.mem r o) →
              stepStmts loopBody ({ stx with mem := m' }.setReg "k" .nat [] (Tile.scalar k)) =
                some { stx' with mem := m' } := by
        intro k stx _ hI
        rcases hI with ⟨hpm_r, hpn_r, hOBN_r, hOK_r, hAP_r, hBP_r, ⟨vAcc, hAcc_r⟩⟩
        let t0 := stx.setReg "k" .nat [] (Tile.scalar k)
        -- b1: bs_ptrs
        let vBSP : Tile .ptr [BK, BN] :=
          ⟨fun ⟨ik, ⟨jn, _⟩⟩ => (bs_ptr, ((ik.val + k * BK) / gs) * sbsk + ((pn * BN + jn.val) % N) * sbsn)⟩
        let t1 := t0.setReg "bs_ptrs" .ptr [BK, BN] vBSP
        have hB1 := stepStmt_assign_forall "bs_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase bs_ptr)
             (Op.add NumericDType.nat Broadcast.nil.consL.consR
               (Op.mul NumericDType.nat Broadcast.scalarR
                 (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                   (Op.add NumericDType.nat Broadcast.scalarR
                     (Op.expandDim 1 (Op.ref .nat [BK] "offs_k"))
                     (Op.mul NumericDType.nat Broadcast.nil
                       (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                       (Op.constNat 1)))
                   ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat gs) (Op.constNat 0)).natRequire
                     (Op.constNat gs)))
                 (Op.constNat sbsk))
               (Op.mul NumericDType.nat Broadcast.scalarR
                 (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat sbsn))))) t0 vBSP (by
          have hOK0 : evalOp (Op.ref .nat [BK] "offs_k") t0 = some vOK := by
            simp [evalOp_ref, t0, BlockState.setReg, hOK_r]
          have hOBN0 : evalOp (Op.ref .nat [BN] "offs_bn") t0 = some vOBN := by
            simp [evalOp_ref, t0, BlockState.setReg, hOBN_r]
          have hk0 : evalOp (Op.ref .nat [] "k") t0 = some (Tile.scalar k) := by
            simp [evalOp_ref, t0, BlockState.setReg]
          have hReqGs := evalOp_natRequire_ne_zero (Op.constNat gs) t0 gs (evalOp_constNat _ _) hgs
          simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
            evalOp_floorDiv_l, evalOp_expandDim_1, evalOp_expandDim_0, hOK0, hOBN0, hk0, hReqGs,
            evalOp_constNat, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
          simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, IntegralDType.floorDiv, Tile.scalar,
            vOK, vOBN, vBSP, Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
        -- b2: bzp_ptrs
        let vBZP : Tile .ptr [BK, BN] :=
          ⟨fun ⟨ik, ⟨jn, _⟩⟩ => (bzp_ptr, ((ik.val + k * BK) / gs) * sbzpk + (((pn * BN + jn.val) % N) / 8) * sbzpn)⟩
        let t2 := t1.setReg "bzp_ptrs" .ptr [BK, BN] vBZP
        have hB2 := stepStmt_assign_forall "bzp_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase bzp_ptr)
             (Op.add NumericDType.nat Broadcast.nil.consL.consR
               (Op.mul NumericDType.nat Broadcast.scalarR
                 (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                   (Op.add NumericDType.nat Broadcast.scalarR
                     (Op.expandDim 1 (Op.ref .nat [BK] "offs_k"))
                     (Op.mul NumericDType.nat Broadcast.nil
                       (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                       (Op.constNat 1)))
                   ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat gs) (Op.constNat 0)).natRequire
                     (Op.constNat gs)))
                 (Op.constNat sbzpk))
               (Op.mul NumericDType.nat Broadcast.scalarR
                 (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                   (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat 8))
                 (Op.constNat sbzpn))))) t1 vBZP (by
          have hOK1 : evalOp (Op.ref .nat [BK] "offs_k") t1 = some vOK := by
            simp [evalOp_ref, t1, t0, BlockState.setReg, hOK_r]
          have hOBN1 : evalOp (Op.ref .nat [BN] "offs_bn") t1 = some vOBN := by
            simp [evalOp_ref, t1, t0, BlockState.setReg, hOBN_r]
          have hk1 : evalOp (Op.ref .nat [] "k") t1 = some (Tile.scalar k) := by
            simp [evalOp_ref, t1, t0, BlockState.setReg]
          have hReqGs := evalOp_natRequire_ne_zero (Op.constNat gs) t1 gs (evalOp_constNat _ _) hgs
          simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
            evalOp_floorDiv_l, evalOp_expandDim_1, evalOp_expandDim_0, hOK1, hOBN1, hk1, hReqGs,
            evalOp_constNat, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
          simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, IntegralDType.floorDiv, Tile.scalar,
            vOK, vOBN, vBZP, Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
        -- b3: b_shift_bits
        let vBSB : Tile .nat [BK, 1] := ⟨fun ⟨ik, ⟨_, _⟩⟩ => (ik.val % 8) * 4⟩
        let t3 := t2.setReg "b_shift_bits" .nat [BK, 1] vBSB
        have hB3 := stepStmt_assign_forall "b_shift_bits" ((Op.mul NumericDType.nat Broadcast.scalarR
             (Op.tritonMod IntegralDType.nat Broadcast.scalarR
               (Op.expandDim 1 (Op.ref .nat [BK] "offs_k")) (Op.constNat 8))
             (Op.constNat 4))) t2 vBSB (by
          have hOK2 : evalOp (Op.ref .nat [BK] "offs_k") t2 = some vOK := by
            simp [evalOp_ref, t2, t1, t0, BlockState.setReg, hOK_r]
          have hExp : evalOp (Op.expandDim (shape := [BK]) 1 (Op.ref .nat [BK] "offs_k")) t2 =
              some (Tile.expandDim 1 vOK) := by
            rw [evalOp_expandDim, hOK2]; rfl
          simp only [Op.tritonMod, evalOp_mul_l, evalOp_mod_l, evalOp_constNat]
          erw [hExp]
          simp only [Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨j0, u⟩⟩; cases u; rfl)
          (by rw [Op.SafeAt]; refine ⟨?_, by rw [Op.SafeAt]; trivial⟩; rw [Op.SafeAt]
              exact ⟨by erw [safeAt_expandDim_gen, Op.SafeAt]; trivial, by rw [Op.SafeAt]; trivial⟩)
        -- b4: bzp_shift_bits
        let vBZPSB : Tile .nat [1, BN] := ⟨fun ⟨_, ⟨jn, _⟩⟩ => (((pn * BN + jn.val) % N) % 8) * 4⟩
        let t4 := t3.setReg "bzp_shift_bits" .nat [1, BN] vBZPSB
        have hB4 := stepStmt_assign_forall "bzp_shift_bits" ((Op.mul NumericDType.nat Broadcast.scalarR
             (Op.tritonMod IntegralDType.nat Broadcast.scalarR
               (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat 8))
             (Op.constNat 4))) t3 vBZPSB (by
          have hOBN3 : evalOp (Op.ref .nat [BN] "offs_bn") t3 = some vOBN := by
            simp [evalOp_ref, t3, t2, t1, t0, BlockState.setReg, hOBN_r]
          simp [Op.tritonMod, evalOp_mod_l, evalOp_expandDim_0, hOBN3, evalOp_constNat]
          apply Tile.ext; intro ⟨i0, ⟨jn, u⟩⟩; cases u; rfl) (by simp [Op.SafeAt])
        -- b5: k_mask
        let vKM : Tile .bool [BK] := ⟨fun ⟨ik, _⟩ => decide (ik.val + k * BK < K)⟩
        let t5 := t4.setReg "k_mask" .bool [BK] vKM
        have hB5 := stepStmt_assign_forall "k_mask" ((Op.lt ComparableDType.nat Broadcast.scalarR
             (Op.add NumericDType.nat Broadcast.scalarR (Op.ref .nat [BK] "offs_k")
               (Op.mul NumericDType.nat Broadcast.nil
                 (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                 (Op.constNat 1)))
             (Op.constNat K))) t4 vKM (by
          have hOK4 : evalOp (Op.ref .nat [BK] "offs_k") t4 = some vOK := by
            simp [evalOp_ref, t4, t3, t2, t1, t0, BlockState.setReg, hOK_r]
          have hk4 : evalOp (Op.ref .nat [] "k") t4 = some (Tile.scalar k) := by
            simp [evalOp_ref, t4, t3, t2, t1, t0, BlockState.setReg]
          simp only [evalOp_lt_l, evalOp_add_l, evalOp_mul_l, hOK4, hk4, evalOp_constNat,
            Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, u⟩; cases u
          simp [-Tile.scalar_eta, Tile.cop, Tile.bop, ComparableDType.lt, NumericDType.add, NumericDType.mul,
            Tile.scalar, vOK, vKM, Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
        -- b6: load a
        have hAP5 : evalOp (Op.ref .ptr [BM, BK] "a_ptrs") t5 = some (mkAP k) := by
          simp [evalOp_ref, t5, t4, t3, t2, t1, t0, BlockState.setReg, hAP_r]
        have hKMA5 : evalOp (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
            (Op.expandDim 0 (Op.ref .bool [BK] "k_mask"))) t5 =
            some ⟨fun ⟨_, ⟨ik, _⟩⟩ => decide (ik.val + k * BK < K)⟩ := by
          have hKM5 : evalOp (Op.ref .bool [BK] "k_mask") t5 = some vKM := by
            simp [evalOp_ref, t5, BlockState.setReg]
          simp only [evalOp_remap_l, evalOp_expandDim_0, hKM5, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u; rfl
        obtain ⟨vA, hLoadA, hLoadAM⟩ := evalOp_load_ptr_maskOther_forall (dt := .real)
          (Op.ref .ptr [BM, BK] "a_ptrs")
          (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
            (Op.expandDim 0 (Op.ref .bool [BK] "k_mask")))
          ((Op.const 0).broadcast [BM, BK]) .zero
          (readDom a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM idx)
          t5 (mkAP k) _ ⟨fun _ => some (0 : ℝ)⟩
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          hAP5 hKMA5 (by simp [evalOp_broadcast_l])
          (by
            intro ⟨im, ⟨ik, u⟩⟩ hact; cases u
            have hlt : ik.val + k * BK < K := of_decide_eq_true hact
            exact Or.inl (Or.inl ⟨rfl, im, ik.val + k * BK, hlt, rfl⟩))
        let t6 := t5.setReg "a" .real [BM, BK] vA
        -- b7: load b (.int)
        have hBP6 : evalOp (Op.ref .ptr [BK, BN] "b_ptrs") t6 = some (mkBP k) := by
          simp [evalOp_ref, t6, t5, t4, t3, t2, t1, t0, BlockState.setReg, hBP_r]
        have hKMB6 : evalOp (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
            (Op.expandDim 1 (Op.ref .bool [BK] "k_mask"))) t6 =
            some ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (ik.val + k * BK < K)⟩ := by
          have hKM6 : evalOp (Op.ref .bool [BK] "k_mask") t6 = some vKM := by
            simp [evalOp_ref, t6, t5, BlockState.setReg]
          simp only [evalOp_remap_l, evalOp_expandDim_1, hKM6, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
        obtain ⟨vBi, hLoadB, hLoadBM⟩ := evalOp_load_ptr_maskOther_forall (dt := .int)
          (Op.ref .ptr [BK, BN] "b_ptrs")
          (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
            (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
          ((Op.constInt 0).broadcast [BK, BN]) .zero
          (readDom a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM idx)
          t6 (mkBP k) _ ⟨fun _ => (0 : Int)⟩
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          hBP6 hKMB6 (by simp)
          (by
            intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
            have hlt : ik.val + k * BK < K := of_decide_eq_true hact
            exact Or.inl (Or.inr ⟨rfl, jn, ik.val + k * BK, hlt, rfl⟩))
        let t7 := t6.setReg "b" .int [BK, BN] vBi
        -- b8: load bs
        have hBSP7 : evalOp (Op.ref .ptr [BK, BN] "bs_ptrs") t7 = some vBSP := by
          simp [evalOp_ref, t7, t6, t5, t4, t3, t2, t1, BlockState.setReg]
        have hKMB7 : evalOp (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
            (Op.expandDim 1 (Op.ref .bool [BK] "k_mask"))) t7 =
            some ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (ik.val + k * BK < K)⟩ := by
          have hKM7 : evalOp (Op.ref .bool [BK] "k_mask") t7 = some vKM := by
            simp [evalOp_ref, t7, t6, t5, BlockState.setReg]
          simp only [evalOp_remap_l, evalOp_expandDim_1, hKM7, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
        obtain ⟨vBs, hLoadBs, hLoadBsM⟩ := evalOp_load_ptr_maskOther_forall (dt := .real)
          (Op.ref .ptr [BK, BN] "bs_ptrs")
          (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
            (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
          ((Op.const 0).broadcast [BK, BN]) .zero
          (readDom a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM idx)
          t7 vBSP _ ⟨fun _ => some (0 : ℝ)⟩
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          hBSP7 hKMB7 (by simp [evalOp_broadcast_l])
          (by
            intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
            have hlt : ik.val + k * BK < K := of_decide_eq_true hact
            exact Or.inr (Or.inl ⟨rfl, jn, ik.val + k * BK, hlt, rfl⟩))
        let t8 := t7.setReg "bs" .real [BK, BN] vBs
        -- b9: load bzp
        have hBZP8 : evalOp (Op.ref .ptr [BK, BN] "bzp_ptrs") t8 = some vBZP := by
          simp [evalOp_ref, t8, t7, t6, t5, t4, t3, t2, BlockState.setReg]
        have hKMB8 : evalOp (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
            (Op.expandDim 1 (Op.ref .bool [BK] "k_mask"))) t8 =
            some ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (ik.val + k * BK < K)⟩ := by
          have hKM8 : evalOp (Op.ref .bool [BK] "k_mask") t8 = some vKM := by
            simp [evalOp_ref, t8, t7, t6, t5, BlockState.setReg]
          simp only [evalOp_remap_l, evalOp_expandDim_1, hKM8, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
        obtain ⟨vBzp, hLoadBzp, hLoadBzpM⟩ := evalOp_load_ptr_maskOther_forall (dt := .int)
          (Op.ref .ptr [BK, BN] "bzp_ptrs")
          (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
            (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
          ((Op.constInt 0).broadcast [BK, BN]) .zero
          (readDom a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM idx)
          t8 vBZP _ ⟨fun _ => (0 : Int)⟩
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          hBZP8 hKMB8 (by simp)
          (by
            intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
            have hlt : ik.val + k * BK < K := of_decide_eq_true hact
            exact Or.inr (Or.inr ⟨rfl, jn, ik.val + k * BK, hlt, rfl⟩))
        let t9 := t8.setReg "bzp" .int [BK, BN] vBzp
        -- b10: int_b
        have hReqBSB : evalOp ((Op.lt ComparableDType.nat Broadcast.scalarR
            (Op.ref .nat [BK, 1] "b_shift_bits") (Op.constNat 32)).natRequire
            (Op.ref .nat [BK, 1] "b_shift_bits")) t9 = some vBSB := by
          have hBSB9 : evalOp (Op.ref .nat [BK, 1] "b_shift_bits") t9 = some vBSB := by
            simp [evalOp_ref, t9, t8, t7, t6, t5, t4, t3, BlockState.setReg]
          simp only [evalOp_natRequire_l, evalOp_lt_l, hBSB9, evalOp_constNat, Option.bind_some]
          rw [if_pos]
          rw [List.all_eq_true]
          intro ⟨ik, ⟨j0, u⟩⟩ _; cases u
          change decide ((ik.val % 8) * 4 < 32) = Bool.true
          rw [decide_eq_true_eq]
          have : ik.val % 8 < 8 := Nat.mod_lt _ (by omega)
          omega
        obtain ⟨vIntB, hvIntB⟩ := evalOp_intBitAnd_intShiftRight_const 32 Broadcast.nil.consR.consSame
          (Op.ref .int [BK, BN] "b")
          ((Op.lt ComparableDType.nat Broadcast.scalarR
            (Op.ref .nat [BK, 1] "b_shift_bits") (Op.constNat 32)).natRequire
            (Op.ref .nat [BK, 1] "b_shift_bits")) 15 t9 vBi vBSB
          (by simp [evalOp_ref, t9, t8, t7, BlockState.setReg]) hReqBSB
        let t10 := t9.setReg "int_b" .int [BK, BN] vIntB
        have hB10 := stepStmt_assign_forall "int_b" ((Op.unsignedToInt 32
             (Op.bitAnd Broadcast.scalarR
               (Op.intToUnsigned 32
                 (Op.intShiftRight Broadcast.nil.consR.consSame (Op.ref .int [BK, BN] "b")
                   ((Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [BK, 1] "b_shift_bits")
                     (Op.constNat 32)).natRequire (Op.ref .nat [BK, 1] "b_shift_bits"))))
               (Op.intToUnsigned 32 (Op.constInt 15))))) t9 vIntB hvIntB (by simp [Op.SafeAt])
        -- b11: int_bzp
        have hReqBZPSB : evalOp ((Op.lt ComparableDType.nat Broadcast.scalarR
            (Op.ref .nat [1, BN] "bzp_shift_bits") (Op.constNat 32)).natRequire
            (Op.ref .nat [1, BN] "bzp_shift_bits")) t10 = some vBZPSB := by
          have hBZPSB10 : evalOp (Op.ref .nat [1, BN] "bzp_shift_bits") t10 = some vBZPSB := by
            simp [evalOp_ref, t10, t9, t8, t7, t6, t5, t4, BlockState.setReg]
          simp only [evalOp_natRequire_l, evalOp_lt_l, hBZPSB10, evalOp_constNat, Option.bind_some]
          rw [if_pos]
          rw [List.all_eq_true]
          intro ⟨i0, ⟨jn, u⟩⟩ _; cases u
          change decide ((((pn * BN + jn.val) % N) % 8) * 4 < 32) = Bool.true
          rw [decide_eq_true_eq]
          have : ((pn * BN + jn.val) % N) % 8 < 8 := Nat.mod_lt _ (by omega)
          omega
        obtain ⟨vIntBzp, hvIntBzp⟩ := evalOp_intBitAnd_intShiftRight_const 32 Broadcast.nil.consSame.consR
          (Op.ref .int [BK, BN] "bzp")
          ((Op.lt ComparableDType.nat Broadcast.scalarR
            (Op.ref .nat [1, BN] "bzp_shift_bits") (Op.constNat 32)).natRequire
            (Op.ref .nat [1, BN] "bzp_shift_bits")) 15 t10 vBzp vBZPSB
          (by simp [evalOp_ref, t10, t9, BlockState.setReg]) hReqBZPSB
        let t11 := t10.setReg "int_bzp" .int [BK, BN] vIntBzp
        have hB11 := stepStmt_assign_forall "int_bzp" ((Op.unsignedToInt 32
             (Op.bitAnd Broadcast.scalarR
               (Op.intToUnsigned 32
                 (Op.intShiftRight Broadcast.nil.consSame.consR (Op.ref .int [BK, BN] "bzp")
                   ((Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [1, BN] "bzp_shift_bits")
                     (Op.constNat 32)).natRequire (Op.ref .nat [1, BN] "bzp_shift_bits"))))
               (Op.intToUnsigned 32 (Op.constInt 15))))) t10 vIntBzp hvIntBzp (by simp [Op.SafeAt])
        -- b12: b (.real)
        have hEvalBr : ∃ vBr, evalOp (Op.castFloat .real .real
            (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
              (Op.sub NumericDType.int Broadcast.nil.consSame.consSame
                (Op.ref .int [BK, BN] "int_b") (Op.ref .int [BK, BN] "int_bzp")).intToReal
              (Op.ref .real [BK, BN] "bs"))) t11 = some vBr := by
          have h1 : evalOp (Op.ref .int [BK, BN] "int_b") t11 = some vIntB := by
            simp [evalOp_ref, t11, t10, BlockState.setReg]
          have h2 : evalOp (Op.ref .int [BK, BN] "int_bzp") t11 = some vIntBzp := by
            simp [evalOp_ref, t11, BlockState.setReg]
          have h3 : evalOp (Op.ref .real [BK, BN] "bs") t11 = some vBs := by
            simp [evalOp_ref, t11, t10, t9, t8, BlockState.setReg]
          have hMul : ∃ vm, evalOp (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
              (Op.sub NumericDType.int Broadcast.nil.consSame.consSame
                (Op.ref .int [BK, BN] "int_b") (Op.ref .int [BK, BN] "int_bzp")).intToReal
              (Op.ref .real [BK, BN] "bs")) t11 = some vm := by
            rw [evalOp_mul_l, evalOp_intToReal_l, evalOp_sub, h1]
            simp only [bind, Option.bind_some]
            rw [h2]; simp only [Option.bind_some]
            rw [h3]; exact ⟨_, rfl⟩
          obtain ⟨vm, hvm⟩ := hMul
          rw [evalOp_castFloat]; erw [hvm]; exact ⟨_, rfl⟩
        obtain ⟨vBr, hvBr⟩ := hEvalBr
        let t12 := t11.setReg "b" .real [BK, BN] vBr
        have hB12 := stepStmt_assign_forall "b" ((Op.castFloat .real .real
             (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
               (Op.sub NumericDType.int Broadcast.nil.consSame.consSame
                 (Op.ref .int [BK, BN] "int_b") (Op.ref .int [BK, BN] "int_bzp")).intToReal
               (Op.ref .real [BK, BN] "bs")))) t11 vBr hvBr
          (by rw [safeAt_castFloat]; simp [Op.SafeAt])
        -- b13: accumulator
        have hEvalAcc : ∃ vAcc', evalOp (Op.add NumericDType.real Broadcast.nil.consSame.consSame
            (Op.ref .real [BM, BN] "accumulator")
            ((Op.ref .real [BM, BK] "a").dot (batch := [])
              (Op.castFloat .real .real (Op.ref .real [BK, BN] "b")))) t12 = some vAcc' := by
          have h1 : evalOp (Op.ref .real [BM, BN] "accumulator") t12 = some vAcc := by
            simp [evalOp_ref, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
              BlockState.setReg, hAcc_r]
          have h2 : evalOp (Op.ref .real [BM, BK] "a") t12 = some vA := by
            simp [evalOp_ref, t12, t11, t10, t9, t8, t7, t6, BlockState.setReg]
          have h3 : evalOp (Op.ref .real [BK, BN] "b") t12 = some vBr := by
            simp [evalOp_ref, t12, BlockState.setReg]
          exact evalOp_add_dot_castReal_some h1 h2 h3
        obtain ⟨vAcc', hvAcc'⟩ := hEvalAcc
        let t13 := t12.setReg "accumulator" .real [BM, BN] vAcc'
        have hB13 := stepStmt_assign_forall "accumulator" ((Op.add NumericDType.real Broadcast.nil.consSame.consSame (Op.ref .real [BM, BN] "accumulator")
             ((Op.ref .real [BM, BK] "a").dot (batch := [])
               (Op.castFloat .real .real (Op.ref .real [BK, BN] "b"))))) t12 vAcc' hvAcc'
          (by rw [Op.SafeAt]; refine ⟨by rw [Op.SafeAt]; trivial, ?_⟩
              erw [safeAt_dot]; refine ⟨by unfold Op.SafeAt; trivial, ?_⟩
              erw [safeAt_castFloat]; unfold Op.SafeAt; trivial)
        -- b14: a_ptrs += BK * 1 * sak
        let t14 := t13.setReg "a_ptrs" .ptr [BM, BK] (mkAP (k + 1))
        have hB14 := stepStmt_assign_forall "a_ptrs" ((Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptrs")
             (Op.mul NumericDType.nat Broadcast.nil
               (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1)) (Op.constNat sak)))) t13 (mkAP (k + 1)) (by
          have hAP13 : evalOp (Op.ref .ptr [BM, BK] "a_ptrs") t13 = some (mkAP k) := by
            simp [evalOp_ref, t13, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
              BlockState.setReg, hAP_r]
          simp only [evalOp_ptrAdd_l, evalOp_mul_l, hAP13, evalOp_constNat, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.bop, NumericDType.mul, Tile.scalar, mkAP,
            Broadcast.leftIndex, Broadcast.rightIndex]
          congr 1; ring) (by simp [Op.SafeAt])
        -- b15: b_ptrs += (BK * 1 * sbk) / 8
        let t15 := t14.setReg "b_ptrs" .ptr [BK, BN] (mkBP (k + 1))
        have hB15 := stepStmt_assign_forall "b_ptrs" ((Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptrs")
             (Op.tritonDiv IntegralDType.nat Broadcast.nil
               (Op.mul NumericDType.nat Broadcast.nil
                 (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1)) (Op.constNat sbk))
               (Op.constNat 8)))) t14 (mkBP (k + 1)) (by
          have hBP14 : evalOp (Op.ref .ptr [BK, BN] "b_ptrs") t14 = some (mkBP k) := by
            simp [evalOp_ref, t14, t13, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
              BlockState.setReg, hBP_r]
          simp only [evalOp_ptrAdd_l, evalOp_floorDiv_l, evalOp_mul_l, hBP14, evalOp_constNat,
            Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.bop, NumericDType.mul, IntegralDType.floorDiv, Tile.scalar, mkBP,
            Broadcast.leftIndex, Broadcast.rightIndex]
          congr 1
          change ((ik.val + k * BK) / 8) * sbk + ((pn * BN + jn.val) % N) * sbn +
            (BK * 1 * sbk) / 8 =
            ((ik.val + (k + 1) * BK) / 8) * sbk + ((pn * BN + jn.val) % N) * sbn
          rw [hStepB]
          have hDiv : (ik.val + (k + 1) * BK) / 8 = (ik.val + k * BK) / 8 + qK := by
            have hEq : ik.val + (k + 1) * BK = (ik.val + k * BK) + 8 * qK := by
              have hStep : (k + 1) * BK = k * BK + 8 * qK := by rw [hqK]; ring
              omega
            rw [hEq, Nat.add_mul_div_left _ _ (by omega)]
          rw [hDiv, Nat.add_mul]
          ring) (by simp [Op.SafeAt])
        have hInv' : Inv (k + 1) t15 := by
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ⟨vAcc', ?_⟩⟩ <;>
            simp [t15, t14, t13, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
              BlockState.setReg, hpm_r, hpn_r, hOBN_r, hOK_r]
        have ht15Mem : t15.mem = stx.mem := by
          simp only [t15, t14, t13, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
            BlockState.setReg]
        refine ⟨t15, ?_, ht15Mem, hInv', ?_⟩
        · have hB6 : stepStmt (Stmt.assign .real [BM, BK] "a" (Op.load .real (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.expandDim 0 (Op.ref .bool [BK] "k_mask")))
                ((Op.const 0).broadcast [BM, BK])))) t5 = some t6 := by
            rw [stepStmt]; simp [hLoadA, t6]
          have hB7 : stepStmt (Stmt.assign .int [BK, BN] "b" (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
                ((Op.constInt 0).broadcast [BK, BN])))) t6 = some t7 := by
            rw [stepStmt]; simp [hLoadB, t7]
          have hB8 : stepStmt (Stmt.assign .real [BK, BN] "bs" (Op.load .real (MemAccess.ptr (Op.ref .ptr [BK, BN] "bs_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
                ((Op.const 0).broadcast [BK, BN])))) t7 = some t8 := by
            rw [stepStmt]; simp [hLoadBs, t8]
          have hB9 : stepStmt (Stmt.assign .int [BK, BN] "bzp" (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "bzp_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
                ((Op.constInt 0).broadcast [BK, BN])))) t8 = some t9 := by
            rw [stepStmt]; simp [hLoadBzp, t9]
          dsimp only [loopBody]
          rw [stepStmts.cons_some hB1.1, stepStmts.cons_some hB2.1]
          erw [stepStmts.cons_some hB3.1, stepStmts.cons_some hB4.1]
          rw [stepStmts.cons_some hB5.1]
          erw [stepStmts.cons_some hB6, stepStmts.cons_some hB7,
               stepStmts.cons_some hB8, stepStmts.cons_some hB9]
          rw [stepStmts.cons_some hB10.1, stepStmts.cons_some hB11.1]
          erw [stepStmts.cons_some hB12.1, stepStmts.cons_some hB13.1]
          rw [stepStmts.cons_some hB14.1, stepStmts.cons_some hB15.1]
          exact stepStmts.nil
        · intro m' hAg'
          have hB6' : stepStmt (Stmt.assign .real [BM, BK] "a" (Op.load .real (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.expandDim 0 (Op.ref .bool [BK] "k_mask")))
                ((Op.const 0).broadcast [BM, BK])))) { t5 with mem := m' } =
              some { t6 with mem := m' } := by
            rw [stepStmt]; simp only [hLoadAM m' hAg', t6, BlockState.setReg]; rfl
          have hB7' : stepStmt (Stmt.assign .int [BK, BN] "b" (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
                ((Op.constInt 0).broadcast [BK, BN])))) { t6 with mem := m' } =
              some { t7 with mem := m' } := by
            rw [stepStmt]; simp only [hLoadBM m' hAg', t7, BlockState.setReg]; rfl
          have hB8' : stepStmt (Stmt.assign .real [BK, BN] "bs" (Op.load .real (MemAccess.ptr (Op.ref .ptr [BK, BN] "bs_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
                ((Op.const 0).broadcast [BK, BN])))) { t7 with mem := m' } =
              some { t8 with mem := m' } := by
            rw [stepStmt]; simp only [hLoadBsM m' hAg', t8, BlockState.setReg]; rfl
          have hB9' : stepStmt (Stmt.assign .int [BK, BN] "bzp" (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "bzp_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
                ((Op.constInt 0).broadcast [BK, BN])))) { t8 with mem := m' } =
              some { t9 with mem := m' } := by
            rw [stepStmt]; simp only [hLoadBzpM m' hAg', t9, BlockState.setReg]; rfl
          have hT0m : ({ stx with mem := m' }.setReg "k" .nat [] (Tile.scalar k)) =
              { t0 with mem := m' } := rfl
          dsimp only [loopBody]
          rw [hT0m, stepStmts.cons_some (hB1.2 m'), stepStmts.cons_some (hB2.2 m')]
          erw [stepStmts.cons_some (hB3.2 m'), stepStmts.cons_some (hB4.2 m')]
          rw [stepStmts.cons_some (hB5.2 m')]
          erw [stepStmts.cons_some hB6', stepStmts.cons_some hB7',
               stepStmts.cons_some hB8', stepStmts.cons_some hB9']
          rw [stepStmts.cons_some (hB10.2 m'), stepStmts.cons_some (hB11.2 m')]
          erw [stepStmts.cons_some (hB12.2 m'), stepStmts.cons_some (hB13.2 m')]
          rw [stepStmts.cons_some (hB14.2 m'), stepStmts.cons_some (hB15.2 m')]
          exact stepStmts.nil
      obtain ⟨sLoop, hLoop, hLoopMem, hLoopInv, hLoopM⟩ :=
        stepForRangeAux_readonly "k" loopBody
          (readDom a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN GM idx)
          Inv nK hLoopStep 0 s17 (Nat.zero_le _) hInv0
      rcases hLoopInv with ⟨hpm_l, hpn_l, _, _, _, _, ⟨vAccF, hAcc_l⟩⟩
      have hKStop : ∀ (stx : BlockState),
          evalOp (Op.div NumericDType.nat Broadcast.nil
            (Op.sub NumericDType.nat Broadcast.nil
              (Op.add NumericDType.nat Broadcast.nil (Op.constNat K)
                (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1)))
              (Op.constNat 1))
            (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1))) stx =
            some (Tile.scalar nK) := by
        intro stx
        simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.mul,
          NumericDType.div, Tile.scalar, nK, cdiv]
      have hLoopStmt : stepStmt (Stmt.forRangeDyn "k" (Op.constNat 0)
          (Op.div NumericDType.nat Broadcast.nil
            (Op.sub NumericDType.nat Broadcast.nil
              (Op.add NumericDType.nat Broadcast.nil (Op.constNat K)
                (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1)))
              (Op.constNat 1))
            (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1)))
          (Op.constNat 1) loopBody) s17 = some sLoop := by
        rw [stepStmt]; simp only [evalOp_constNat, hKStop s17, Tile.scalar]; exact hLoop
      have hLoopStmt' : stepStmt (Stmt.forRangeDyn "k" (Op.constNat 0)
          (Op.div NumericDType.nat Broadcast.nil
            (Op.sub NumericDType.nat Broadcast.nil
              (Op.add NumericDType.nat Broadcast.nil (Op.constNat K)
                (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1)))
              (Op.constNat 1))
            (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat 1)))
          (Op.constNat 1) loopBody) { s17 with mem := m } = some { sLoop with mem := m } := by
        rw [stepStmt]; simp only [evalOp_constNat, hKStop { s17 with mem := m }, Tile.scalar]
        exact hLoopM m (by
          simpa [s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
            BlockState.setReg] using hAgree)
      -- 19: c
      have hEvalC : ∃ vC, evalOp (Op.castFloat .real .real (Op.ref .real [BM, BN] "accumulator")) sLoop = some vC := by
        have hAccL : evalOp (Op.ref .real [BM, BN] "accumulator") sLoop = some vAccF := by
          simp [evalOp_ref, hAcc_l]
        simp only [evalOp_castFloat_real_real, hAccL, Option.bind_some]
        exact ⟨_, rfl⟩
      obtain ⟨vC, hvC⟩ := hEvalC
      let s19 := sLoop.setReg "c" .real [BM, BN] vC
      have ⟨hS19, hS19'⟩ := stepStmt_assign_pair "c" (Op.castFloat FloatDType.real FloatDType.real (Op.ref TileDType.real [BM, BN] "accumulator")) sLoop m vC hvC
        (by rw [safeAt_castFloat]; simp [Op.SafeAt])
      -- 20: offs_cm
      let vOCM : Tile .nat [BM] := ⟨fun ⟨im, _⟩ => pm * BM + im.val⟩
      let s20 := s19.setReg "offs_cm" .nat [BM] vOCM
      have ⟨hS20, hS20'⟩ := stepStmt_assign_pair "offs_cm" (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_m") (Op.constNat BM)) (Op.arange BM)) s19 m vOCM (by
        have hpm19 : evalOp (Op.ref .nat [] "pid_m") s19 = some (Tile.scalar pm) := by
          simp [evalOp_ref, s19, BlockState.setReg, hpm_l]
        simp only [evalOp_add_l, evalOp_mul_l, hpm19, evalOp_constNat, evalOp_arange, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 21: offs_cn
      let vOCN : Tile .nat [BN] := ⟨fun ⟨jn, _⟩ => pn * BN + jn.val⟩
      let s21 := s20.setReg "offs_cn" .nat [BN] vOCN
      have ⟨hS21, hS21'⟩ := stepStmt_assign_pair "offs_cn" (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_n") (Op.constNat BN)) (Op.arange BN)) s20 m vOCN (by
        have hpn20 : evalOp (Op.ref .nat [] "pid_n") s20 = some (Tile.scalar pn) := by
          simp [evalOp_ref, s20, s19, BlockState.setReg, hpn_l]
        simp only [evalOp_add_l, evalOp_mul_l, hpn20, evalOp_constNat, evalOp_arange, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 22: c_ptrs
      let vCP : Tile .ptr [BM, BN] :=
        ⟨fun ⟨im, ⟨jn, _⟩⟩ => (c_ptr, scm * (pm * BM + im.val) + scn * (pn * BN + jn.val))⟩
      let s22 := s21.setReg "c_ptrs" .ptr [BM, BN] vCP
      have ⟨hS22, hS22'⟩ := stepStmt_assign_pair "c_ptrs" (Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr) (Op.add NumericDType.nat Broadcast.nil.consL.consR (Op.mul NumericDType.nat Broadcast.scalarL (Op.constNat scm) (Op.expandDim (shape := [BM]) 1 (Op.ref TileDType.nat [BM] "offs_cm"))) (Op.mul NumericDType.nat Broadcast.scalarL (Op.constNat scn) (Op.expandDim (shape := [BN]) 0 (Op.ref TileDType.nat [BN] "offs_cn"))))) s21 m vCP (by
        have hOCM21 : evalOp (Op.ref .nat [BM] "offs_cm") s21 = some vOCM := by
          simp [evalOp_ref, s21, s20, BlockState.setReg]
        have hOCN21 : evalOp (Op.ref .nat [BN] "offs_cn") s21 = some vOCN := by
          simp [evalOp_ref, s21, BlockState.setReg]
        simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
          evalOp_expandDim_1, evalOp_expandDim_0, hOCM21, hOCN21, evalOp_constNat, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
        simp only [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar,
          vOCM, vOCN, vCP, Broadcast.leftIndex, Broadcast.rightIndex, Nat.zero_add, Region.cast]) (by simp [Op.SafeAt])
      -- 23: c_mask
      let vCM : Tile .bool [BM, BN] :=
        ⟨fun ⟨im, ⟨jn, _⟩⟩ => decide (pm * BM + im.val < M) && decide (pn * BN + jn.val < N)⟩
      let s23 := s22.setReg "c_mask" .bool [BM, BN] vCM
      have ⟨hS23, hS23'⟩ := stepStmt_assign_pair "c_mask" (Op.boolAnd Broadcast.nil.consL.consR (Op.lt ComparableDType.nat Broadcast.scalarR (Op.expandDim (shape := [BM]) 1 (Op.ref TileDType.nat [BM] "offs_cm")) (Op.constNat M)) (Op.lt ComparableDType.nat Broadcast.scalarR (Op.expandDim (shape := [BN]) 0 (Op.ref TileDType.nat [BN] "offs_cn")) (Op.constNat N))) s22 m vCM (by
        have hOCM22 : evalOp (Op.ref .nat [BM] "offs_cm") s22 = some vOCM := by
          simp [evalOp_ref, s22, s21, s20, BlockState.setReg]
        have hOCN22 : evalOp (Op.ref .nat [BN] "offs_cn") s22 = some vOCN := by
          simp [evalOp_ref, s22, s21, BlockState.setReg]
        simp only [evalOp_boolAnd_l, evalOp_lt_l, evalOp_expandDim_1, evalOp_expandDim_0,
          hOCM22, hOCN22, evalOp_constNat, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 24: ifThenElse (1 == 1) [store] [atomicAdd]
      obtain ⟨F, F', hStore, hStore', hW, _, _, _, _, _, _, _, _, _, hEq⟩ :=
        stepStmt_store_ptr_mask_structural (dt := .real)
          (Op.ref .ptr [BM, BN] "c_ptrs") (Op.ref .real [BM, BN] "c")
          (Op.ref .bool [BM, BN] "c_mask")
          (own c_ptr M N scm scn BM BN GM idx) s23 m vCP vC vCM
          (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
          (by simp [evalOp_ref, s23, s22, BlockState.setReg])
          (by simp [evalOp_ref, s23, s22, s21, s20, s19, BlockState.setReg])
          (by simp [evalOp_ref, s23, BlockState.setReg])
          (by
            intro ⟨im, ⟨jn, u⟩⟩ hact; cases u
            simp only [vCM, Bool.and_eq_true, decide_eq_true_eq] at hact
            refine ⟨rfl, im, jn, hact.1, hact.2, ?_⟩
            simp only [vCP]; rw [Nat.mul_comm scm, Nat.mul_comm scn])
          (by
            intro r o ⟨hr, im, jn, hm, hn, ho⟩
            refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, ?_, ?_⟩
            · simp [vCM, pm, pn, nM, nN, pid, hm, hn]
            · simp only [vCP, pm, pn, nM, nN, pid]
              exact Prod.ext hr.symm (by rw [ho, Nat.mul_comm scm, Nat.mul_comm scn]))
      have hIf : stepStmt (Stmt.ifThenElse
          (Op.eq ComparableDType.nat Broadcast.nil (Op.constNat 1) (Op.constNat 1))
          [Stmt.store .real [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
            (Op.ref .real [BM, BN] "c") (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))]
          [Stmt.atomicAdd NumericDType.real [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
            (Op.ref .real [BM, BN] "c") (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))]) s23 =
          some F := by
        rw [stepStmt]
        simp only [evalOp_eq_l, evalOp_constNat, Option.bind_some, Tile.cop, ComparableDType.eq,
          Tile.scalar, decide_true]
        rw [stepStmts.cons_some hStore]; exact stepStmts.nil
      have hIf' : stepStmt (Stmt.ifThenElse
          (Op.eq ComparableDType.nat Broadcast.nil (Op.constNat 1) (Op.constNat 1))
          [Stmt.store .real [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
            (Op.ref .real [BM, BN] "c") (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))]
          [Stmt.atomicAdd NumericDType.real [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
            (Op.ref .real [BM, BN] "c") (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))])
          { s23 with mem := m } = some F' := by
        rw [stepStmt]
        simp only [evalOp_eq_l, evalOp_constNat, Option.bind_some, Tile.cop, ComparableDType.eq,
          Tile.scalar, decide_true]
        rw [stepStmts.cons_some hStore']; exact stepStmts.nil
      refine ⟨F, F', ?_, ?_, ?_, hEq⟩
      · rw [stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
            stepStmts.cons_some hS4, stepStmts.cons_some hS5, stepStmts.cons_some hS6,
            stepStmts.cons_some hS7, stepStmts.cons_some hS8, stepStmts.cons_some hS9,
            stepStmts.cons_some hS10, stepStmts.cons_some hS11, stepStmts.cons_some hS12,
            stepStmts.cons_some hS13, stepStmts.cons_some hS14]
        erw [stepStmts.cons_some hS15, stepStmts.cons_some hS16]
        rw [stepStmts.cons_some hS17]
        erw [stepStmts.cons_some hLoopStmt, stepStmts.cons_some hS19, stepStmts.cons_some hS20]
        rw [stepStmts.cons_some hS21]
        erw [stepStmts.cons_some hS22, stepStmts.cons_some hS23]
        rw [stepStmts.cons_some hIf]
        exact stepStmts.nil
      · rw [stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
            stepStmts.cons_some hS4', stepStmts.cons_some hS5', stepStmts.cons_some hS6',
            stepStmts.cons_some hS7', stepStmts.cons_some hS8', stepStmts.cons_some hS9',
            stepStmts.cons_some hS10', stepStmts.cons_some hS11', stepStmts.cons_some hS12',
            stepStmts.cons_some hS13', stepStmts.cons_some hS14']
        erw [stepStmts.cons_some hS15', stepStmts.cons_some hS16']
        rw [stepStmts.cons_some hS17']
        erw [stepStmts.cons_some hLoopStmt', stepStmts.cons_some hS19', stepStmts.cons_some hS20']
        rw [stepStmts.cons_some hS21']
        erw [stepStmts.cons_some hS22', stepStmts.cons_some hS23']
        rw [stepStmts.cons_some hIf']
        exact stepStmts.nil
      · intro r o hnot
        have h1 := hW r o hnot
        have h2 : s23.mem r o = st0.mem r o := by
          simp only [s23, s22, s21, s20, s19, hLoopMem, s17, s16, s15, s14, s13, s12, s11,
            s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg]
        exact h2.symm.trans h1
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne ⟨r, o⟩
      ⟨_, im₁, jn₁, hm₁, hn₁, ho₁⟩ ⟨_, im₂, jn₂, hm₂, hn₂, ho₂⟩
    dsimp only at hm₁ hn₁ ho₁ hm₂ hn₂ ho₂
    have hrc := hLayout _ _ _ _ hm₁ hn₁ hm₂ hn₂ (ho₁.symm.trans ho₂)
    have hpm := (block_coord_inj im₁.isLt im₂.isLt hrc.1).1
    have hpn := (block_coord_inj jn₁.isLt jn₂.isLt hrc.2).1
    have hpid0 := swizzle1_inj hNN hGM (grid2_pid0_lt idx₁) (grid2_pid0_lt idx₂) hpm hpn
    have hpid1 : idx₁.toPids 1 = idx₂.toPids 1 := by
      have h1 := Nat.lt_one_iff.mp (grid2_pid1_lt idx₁)
      have h2 := Nat.lt_one_iff.mp (grid2_pid1_lt idx₂)
      omega
    exact hne (grid2_ext hpid0 hpid1)

end Row9Int4Matmul

/-! ## Section 10: Row 5 — `matmul_persistent_triton` -/

namespace Row5MatmulPersistentTriton

open VeriTile.Bench.Repairs.MatmulPersistentTritonScalarCast.TypedSource

/-- Number of tiles processed by SM `sp` when distributing `numTiles` tiles across `numSMs`. -/
def tilesPerSM (numTiles numSMs sp : Nat) : Nat :=
  numTiles / numSMs + if sp < numTiles % numSMs then 1 else 0

/-- Output footprint for a single tile ordinal `ord` processed by SM `sp`. -/
def ownTile (c_ptr : RegionName) (M N scm scn BM BN GM numSMs sp ord : Nat) : WriteFootprint :=
  let nM := cdiv M BM
  let nN := cdiv N BN
  let agm := min GM nM
  let tid := sp + ord * numSMs
  let pm := swizzleM1 nM nN agm tid
  let pn := swizzleN nM nN agm tid
  fun a =>
    a.1 = c_ptr ∧
    ∃ im : Fin BM, ∃ jn : Fin BN,
      pm * BM + im.val < M ∧ pn * BN + jn.val < N ∧
      a.2 = (pm * BM + im.val) * scm + (pn * BN + jn.val) * scn

/-- Per-SM owned output footprint for `matmul_persistent_triton`: union over all tiles
assigned to SM `idx.toPids 0`. -/
def own (c_ptr : RegionName) (M N scm scn BM BN GM numSMs gridSMs : Nat)
    (idx : GridIndex ⟨[gridSMs]⟩) : WriteFootprint :=
  let sp := idx.toPids 0
  let tps := tilesPerSM (cdiv M BM * cdiv N BN) numSMs sp
  fun a => ∃ ord : Nat, ord < tps ∧ ownTile c_ptr M N scm scn BM BN GM numSMs sp ord a

/-- Tight per-SM read domain for `matmul_persistent_triton`: union over only the tiles assigned
to SM `idx.toPids 0` of their clamped A-rows and B-cols across `k < K`. -/
def readDom (a_ptr b_ptr : RegionName) (M N K sam sak sbk sbn BM BN GM numSMs gridSMs : Nat)
    (idx : GridIndex ⟨[gridSMs]⟩) : WriteFootprint :=
  let nM := cdiv M BM
  let nN := cdiv N BN
  let agm := min GM nM
  let sp := idx.toPids 0
  let tps := tilesPerSM (nM * nN) numSMs sp
  fun a =>
    ∃ ord : Nat, ord < tps ∧
      let tid := sp + ord * numSMs
      let pm := swizzleM1 nM nN agm tid
      let pn := swizzleN nM nN agm tid
      (a.1 = a_ptr ∧
        ∃ im : Fin BM, ∃ k : Nat, k < K ∧
          a.2 = (if pm * BM + im.val < M then pm * BM + im.val else 0) * sam + k * sak) ∨
      (a.1 = b_ptr ∧
        ∃ jn : Fin BN, ∃ k : Nat, k < K ∧
          a.2 = k * sbk + (if pn * BN + jn.val < N then pn * BN + jn.val else 0) * sbn)

/-- Every tile ID assigned to SM `sp < numSMs` lies strictly below `numTiles`. -/
private theorem persistent_tid_lt {numTiles numSMs sp ord : Nat}
    (hSM : 0 < numSMs) (hsp : sp < numSMs) (hord : ord < tilesPerSM numTiles numSMs sp) :
    sp + ord * numSMs < numTiles := by
  have hdiv : numTiles = numSMs * (numTiles / numSMs) + numTiles % numSMs :=
    (Nat.div_add_mod numTiles numSMs).symm
  have hrem : numTiles % numSMs < numSMs := Nat.mod_lt numTiles hSM
  unfold tilesPerSM at hord
  by_cases hlt : sp < numTiles % numSMs
  · simp only [hlt, ite_true] at hord
    have hle : ord ≤ numTiles / numSMs := Nat.lt_succ_iff.mp hord
    have hmul : ord * numSMs ≤ (numTiles / numSMs) * numSMs := Nat.mul_le_mul_right _ hle
    rw [Nat.mul_comm (numTiles / numSMs)] at hmul
    omega
  · simp only [hlt, ite_false, Nat.add_zero] at hord
    have hle : ord + 1 ≤ numTiles / numSMs := hord
    have hmul : (ord + 1) * numSMs ≤ (numTiles / numSMs) * numSMs := Nat.mul_le_mul_right _ hle
    rw [Nat.succ_mul, Nat.mul_comm (numTiles / numSMs)] at hmul
    omega

/-- `matmul_persistent_triton`'s quoted `originalKernel` projects cleanly through `toAlgorithm?`
for every `Storage` variant (`.fp16` and `.f8e4`). -/
theorem matmul_persistent_triton_toAlgorithm_ok (storage : Storage)
    (a_ptr b_ptr c_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn BM BN BK GM numSMs : Nat) :
    let ck := originalKernel storage a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
      BM BN BK GM numSMs
    ck.toAlgorithm? = Except.ok ck.toAlgKernel := by
  cases storage <;>
    simp [originalKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]

/-- Shared lowered kernel parameterized by floating storage dtype `dt` (`.fp16` or `.f8e4`). -/
private def loweredKernel (dt : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn BM BN BK GM numSMs : Nat) : Kernel :=
  { inputs := [a_ptr, b_ptr]
    outputs := [c_ptr]
    body :=
      [Stmt.assign .int [] "start_pid" (Op.programId 0).castNatToInt,
       Stmt.assign .int [] "M" (Op.constNat M).castNatToInt,
       Stmt.assign .int [] "N" (Op.constNat N).castNatToInt,
       Stmt.assign .int [] "K" (Op.constNat K).castNatToInt,
       Stmt.assign .int [] "stride_am" (Op.constNat sam).castNatToInt,
       Stmt.assign .int [] "stride_ak" (Op.constNat sak).castNatToInt,
       Stmt.assign .int [] "stride_bk" (Op.constNat sbk).castNatToInt,
       Stmt.assign .int [] "stride_bn" (Op.constNat sbn).castNatToInt,
       Stmt.assign .int [] "stride_cm" (Op.constNat scm).castNatToInt,
       Stmt.assign .int [] "stride_cn" (Op.constNat scn).castNatToInt,
       Stmt.assign .int [] "num_pid_m"
         (Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat M).castNatToInt
             (Op.constNat BM).castNatToInt)
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat M).castNatToInt
               (Op.constNat BM).castNatToInt)
             (Op.constInt 0)).boolToInt),
       Stmt.assign .int [] "num_pid_n"
         (Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat N).castNatToInt
             (Op.constNat BN).castNatToInt)
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat N).castNatToInt
               (Op.constNat BN).castNatToInt)
             (Op.constInt 0)).boolToInt),
       Stmt.assign .int [] "k_tiles"
         (Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat K).castNatToInt
             (Op.constNat BK).castNatToInt)
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat K).castNatToInt
               (Op.constNat BK).castNatToInt)
             (Op.constInt 0)).boolToInt),
       Stmt.assign .int [] "num_tiles"
         (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
           (Op.ref .int [] "num_pid_n")),
       Stmt.assign .int [] "tiles_per_SM"
         (Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref .int [] "num_tiles")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat numSMs).castNatToInt
               (Op.constInt 0)).intRequire (Op.constNat numSMs).castNatToInt))
           (Op.lt ComparableDType.int Broadcast.nil (Op.ref .int [] "start_pid")
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "num_tiles")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat numSMs).castNatToInt
                 (Op.constInt 0)).intRequire (Op.constNat numSMs).castNatToInt))).boolToInt),
       Stmt.assign .int [] "active_group_m"
         ((Op.lt ComparableDType.int Broadcast.nil (Op.constNat GM).castNatToInt
             (Op.ref .int [] "num_pid_m")).where
           (Op.constNat GM).castNatToInt (Op.ref .int [] "num_pid_m")),
       Stmt.assign .int [] "num_pid_in_group"
         (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "active_group_m")
           (Op.ref .int [] "num_pid_n")),
       Stmt.assign .int [BM] "lanes_m" (Op.arange BM).castNatToInt,
       Stmt.assign .int [BN] "lanes_n" (Op.arange BN).castNatToInt,
       Stmt.assign .int [BK] "offs_k_for_mask" (Op.arange BK).castNatToInt,
       Stmt.forRangeInt "tile_ordinal" (Op.constInt (Int.ofNat 0))
         (Op.ref .int [] "tiles_per_SM") (Op.constNat 1)
         [Stmt.assign .int [] "tile_id"
            (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "start_pid")
              (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "tile_ordinal")
                (Op.constInt (Int.ofNat numSMs)))),
          Stmt.assign .int [] "group_id"
            (Op.truncDiv Broadcast.nil (Op.ref .int [] "tile_id")
              ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
                (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group"))),
          Stmt.assign .int [] "first_pid_m"
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "group_id")
              (Op.ref .int [] "active_group_m")),
          Stmt.assign .int [] "group_size_m"
            ((Op.lt ComparableDType.int Broadcast.nil
                (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
                  (Op.ref .int [] "first_pid_m"))
                (Op.ref .int [] "active_group_m")).where
              (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
                (Op.ref .int [] "first_pid_m"))
              (Op.ref .int [] "active_group_m")),
          Stmt.assign .int [] "pid_m"
            (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "first_pid_m")
              (Op.truncMod Broadcast.nil (Op.ref .int [] "tile_id")
                ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
                  (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m")))),
          Stmt.assign .int [] "pid_n"
            (Op.truncDiv Broadcast.nil
              (Op.truncMod Broadcast.nil (Op.ref .int [] "tile_id")
                ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
                  (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
              ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
                (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m"))),
          Stmt.assign .int [] "start_m"
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m")
              (Op.constInt (Int.ofNat BM))),
          Stmt.assign .int [] "start_n"
            (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n")
              (Op.constInt (Int.ofNat BN))),
          Stmt.assign .int [BM] "offs_cm"
            (Op.add NumericDType.int Broadcast.scalarL (Op.ref .int [] "start_m")
              (Op.ref .int [BM] "lanes_m")),
          Stmt.assign .int [BN] "offs_cn"
            (Op.add NumericDType.int Broadcast.scalarL (Op.ref .int [] "start_n")
              (Op.ref .int [BN] "lanes_n")),
          Stmt.assign .int [BM] "offs_am"
            ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BM] "offs_cm")
                (Op.constNat M).castNatToInt).where
              (Op.ref .int [BM] "offs_cm") ((Op.constInt 0).broadcast [BM])),
          Stmt.assign .int [BN] "offs_bn"
            ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BN] "offs_cn")
                (Op.constNat N).castNatToInt).where
              (Op.ref .int [BN] "offs_cn") ((Op.constInt 0).broadcast [BN])),
          Stmt.assign .real [BM, BN] "accumulator" (Op.full [BM, BN] (Op.const 0)),
          Stmt.forRangeInt "ki" (Op.constInt (Int.ofNat 0)) (Op.ref .int [] "k_tiles") (Op.constNat 1)
            [Stmt.assign .int [BK] "raw_k"
               (Op.add NumericDType.int Broadcast.scalarL
                 (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                   (Op.constNat BK).castNatToInt)
                 (Op.ref .int [BK] "offs_k_for_mask")),
             Stmt.assign .int [BK] "offs_k"
               ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "raw_k")
                   (Op.constNat K).castNatToInt).where
                 (Op.ref .int [BK] "raw_k") ((Op.constInt 0).broadcast [BK])),
             Stmt.assign .ptr [BM, BK] "a_ptrs"
               (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
                 (Op.add NumericDType.int Broadcast.nil.consL.consR
                   (Op.mul NumericDType.int Broadcast.scalarR
                     (Op.expandDim 1 (Op.ref .int [BM] "offs_am")) (Op.constNat sam).castNatToInt)
                   (Op.mul NumericDType.int Broadcast.scalarR
                     (Op.expandDim 0 (Op.ref .int [BK] "offs_k")) (Op.constNat sak).castNatToInt)).castIntToNat),
             Stmt.assign .ptr [BK, BN] "b_ptrs"
               (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
                 (Op.add NumericDType.int Broadcast.nil.consL.consR
                   (Op.mul NumericDType.int Broadcast.scalarR
                     (Op.expandDim 1 (Op.ref .int [BK] "offs_k")) (Op.constNat sbk).castNatToInt)
                   (Op.mul NumericDType.int Broadcast.scalarR
                     (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")) (Op.constNat sbn).castNatToInt)).castIntToNat),
             Stmt.assign dt.toTileDType [BM, BK] "a"
               (Op.load dt.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
                 (MaskOpt.maskOther
                   (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                     (Op.lt ComparableDType.int Broadcast.scalarR
                       (Op.expandDim 0 (Op.ref .int [BK] "offs_k_for_mask"))
                       (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                         (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                           (Op.constNat BK).castNatToInt))))
                   ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BM, BK]))),
             Stmt.assign dt.toTileDType [BK, BN] "b"
               (Op.load dt.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
                 (MaskOpt.maskOther
                   (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                     (Op.lt ComparableDType.int Broadcast.scalarR
                       (Op.expandDim 1 (Op.ref .int [BK] "offs_k_for_mask"))
                       (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                         (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                           (Op.constNat BK).castNatToInt))))
                   ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BK, BN]))),
             Stmt.assign .real [BM, BN] "accumulator"
               (Op.dotAcc (batch := []) dt dt .real (Op.ref dt.toTileDType [BM, BK] "a")
                 (Op.ref dt.toTileDType [BK, BN] "b") (Op.ref .real [BM, BN] "accumulator"))],
          Stmt.assign .ptr [BM, BN] "c_ptrs"
            (Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr)
              (Op.add NumericDType.int Broadcast.nil.consL.consR
                (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat scm).castNatToInt
                  (Op.expandDim 1 (Op.ref .int [BM] "offs_am")))
                (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat scn).castNatToInt
                  (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")))).castIntToNat),
          Stmt.assign .bool [BM, BN] "c_mask"
            (Op.boolAnd Broadcast.nil.consL.consR
              (Op.lt ComparableDType.int Broadcast.scalarR
                (Op.expandDim 1 (Op.ref .int [BM] "offs_cm")) (Op.constNat M).castNatToInt)
              (Op.lt ComparableDType.int Broadcast.scalarR
                (Op.expandDim 0 (Op.ref .int [BN] "offs_cn")) (Op.constNat N).castNatToInt)),
          Stmt.assign dt.toTileDType [BM, BN] "c"
            (Op.castFloat .real dt
              (Op.withPrecision .real IndexComputePrecision.fp32 (Op.ref .real [BM, BN] "accumulator"))),
          Stmt.store dt.toTileDType [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
            (Op.ref dt.toTileDType [BM, BN] "c") (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))]] }

private theorem loweredKernel_structural (dt : FloatDType) (a_ptr b_ptr c_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn BM BN BK GM numSMs gridSMs : Nat)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK)
    (hGM : 0 < GM) (hSM : 0 < numSMs) (hGrid : gridSMs ≤ numSMs)
    (hCA : c_ptr ≠ a_ptr) (hCB : c_ptr ≠ b_ptr)
    (hLayout : Layout2DInjective M N scm scn) (s : BlockState) :
    GridStructural (loweredKernel dt a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn BM BN BK GM numSMs)
      ⟨[gridSMs]⟩
      (own c_ptr M N scm scn BM BN GM numSMs gridSMs)
      (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM numSMs gridSMs) s := by
  have hNN : 0 < cdiv N BN := cdiv_pos hN hBN
  have hNM : 0 < cdiv M BM := cdiv_pos hM hBM
  have hagmPos : 0 < min GM (cdiv M BM) := Nat.lt_min.mpr ⟨hGM, hNM⟩
  apply GridStructural.ofProgram
  · intro st idx _ _
    set st0 := st.withGridIndex idx
    set sp := idx.toPids 0
    have hspLtGrid : sp < gridSMs := grid1_pid0_lt idx
    have hspLtSM : sp < numSMs := Nat.lt_of_lt_of_le hspLtGrid hGrid
    have hst0_p0 : st0.pids 0 = sp :=
      BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_one⟩
    let nM := cdiv M BM
    let nN := cdiv N BN
    let nK := cdiv K BK
    let numTiles := nM * nN
    let tps := tilesPerSM numTiles numSMs sp
    let agm := min GM nM
    let npg := agm * nN
    have hRun : ∀ (m : RegionName → Nat → MemCell),
        (∀ r o, readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM numSMs gridSMs idx (r, o) →
          m r o = st0.mem r o) →
        ∃ F F', exec (loweredKernel dt a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn BM BN BK GM numSMs) st0 = some F ∧
          exec (loweredKernel dt a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn BM BN BK GM numSMs) { st0 with mem := m } = some F' ∧
          BlockState.WriteWithin (own c_ptr M N scm scn BM BN GM numSMs gridSMs idx) st0 F ∧
          ∀ r o, own c_ptr M N scm scn BM BN GM numSMs gridSMs idx (r, o) → F'.mem r o = F.mem r o := by
      intro m hAgree
      unfold exec loweredKernel
      -- 1..10: start_pid & scalar casts
      let s1 := st0.setReg "start_pid" .int [] (Tile.scalar (Int.ofNat sp))
      let s2 := s1.setReg "M" .int [] (Tile.scalar (Int.ofNat M))
      let s3 := s2.setReg "N" .int [] (Tile.scalar (Int.ofNat N))
      let s4 := s3.setReg "K" .int [] (Tile.scalar (Int.ofNat K))
      let s5 := s4.setReg "stride_am" .int [] (Tile.scalar (Int.ofNat sam))
      let s6 := s5.setReg "stride_ak" .int [] (Tile.scalar (Int.ofNat sak))
      let s7 := s6.setReg "stride_bk" .int [] (Tile.scalar (Int.ofNat sbk))
      let s8 := s7.setReg "stride_bn" .int [] (Tile.scalar (Int.ofNat sbn))
      let s9 := s8.setReg "stride_cm" .int [] (Tile.scalar (Int.ofNat scm))
      let s10 := s9.setReg "stride_cn" .int [] (Tile.scalar (Int.ofNat scn))
      have ⟨hS1, hS1'⟩ := stepStmt_assign_pair "start_pid" (Op.programId 0).castNatToInt st0 m
        (Tile.scalar (Int.ofNat sp)) (by simp [hst0_p0]) (by simp [Op.SafeAt])
      have ⟨hS2, hS2'⟩ := stepStmt_assign_pair "M" (Op.constNat M).castNatToInt s1 m
        (Tile.scalar (Int.ofNat M)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS3, hS3'⟩ := stepStmt_assign_pair "N" (Op.constNat N).castNatToInt s2 m
        (Tile.scalar (Int.ofNat N)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS4, hS4'⟩ := stepStmt_assign_pair "K" (Op.constNat K).castNatToInt s3 m
        (Tile.scalar (Int.ofNat K)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS5, hS5'⟩ := stepStmt_assign_pair "stride_am" (Op.constNat sam).castNatToInt s4 m
        (Tile.scalar (Int.ofNat sam)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS6, hS6'⟩ := stepStmt_assign_pair "stride_ak" (Op.constNat sak).castNatToInt s5 m
        (Tile.scalar (Int.ofNat sak)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS7, hS7'⟩ := stepStmt_assign_pair "stride_bk" (Op.constNat sbk).castNatToInt s6 m
        (Tile.scalar (Int.ofNat sbk)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS8, hS8'⟩ := stepStmt_assign_pair "stride_bn" (Op.constNat sbn).castNatToInt s7 m
        (Tile.scalar (Int.ofNat sbn)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS9, hS9'⟩ := stepStmt_assign_pair "stride_cm" (Op.constNat scm).castNatToInt s8 m
        (Tile.scalar (Int.ofNat scm)) (by simp) (by simp [Op.SafeAt])
      have ⟨hS10, hS10'⟩ := stepStmt_assign_pair "stride_cn" (Op.constNat scn).castNatToInt s9 m
        (Tile.scalar (Int.ofNat scn)) (by simp) (by simp [Op.SafeAt])
      -- 11: num_pid_m
      let s11 := s10.setReg "num_pid_m" .int [] (Tile.scalar (Int.ofNat nM))
      have ⟨hS11, hS11'⟩ := stepStmt_assign_pair "num_pid_m" ((Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat M).castNatToInt
             (Op.constNat BM).castNatToInt)
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat M).castNatToInt
               (Op.constNat BM).castNatToInt)
             (Op.constInt 0)).boolToInt)) s10 m (Tile.scalar (Int.ofNat nM))
        (evalOp_int_cdiv_scalar _ _ s10 M BM (by simp) (by simp) hBM) (by simp [Op.SafeAt])
      -- 12: num_pid_n
      let s12 := s11.setReg "num_pid_n" .int [] (Tile.scalar (Int.ofNat nN))
      have ⟨hS12, hS12'⟩ := stepStmt_assign_pair "num_pid_n" ((Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat N).castNatToInt
             (Op.constNat BN).castNatToInt)
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat N).castNatToInt
               (Op.constNat BN).castNatToInt)
             (Op.constInt 0)).boolToInt)) s11 m (Tile.scalar (Int.ofNat nN))
        (evalOp_int_cdiv_scalar _ _ s11 N BN (by simp) (by simp) hBN) (by simp [Op.SafeAt])
      -- 13: k_tiles
      let s13 := s12.setReg "k_tiles" .int [] (Tile.scalar (Int.ofNat nK))
      have ⟨hS13, hS13'⟩ := stepStmt_assign_pair "k_tiles" ((Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.constNat K).castNatToInt
             (Op.constNat BK).castNatToInt)
           (Op.ne ComparableDType.int Broadcast.nil
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.constNat K).castNatToInt
               (Op.constNat BK).castNatToInt)
             (Op.constInt 0)).boolToInt)) s12 m (Tile.scalar (Int.ofNat nK))
        (evalOp_int_cdiv_scalar _ _ s12 K BK (by simp) (by simp) hBK) (by simp [Op.SafeAt])
      -- 14: num_tiles
      let s14 := s13.setReg "num_tiles" .int [] (Tile.scalar (Int.ofNat numTiles))
      have ⟨hS14, hS14'⟩ := stepStmt_assign_pair "num_tiles" ((Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
           (Op.ref .int [] "num_pid_n"))) s13 m (Tile.scalar (Int.ofNat numTiles)) (by
        simp [-Tile.scalar_eta, s13, s12, s11, BlockState.setReg, Tile.bop, NumericDType.mul,
          Tile.scalar, numTiles, nM, nN]) (by simp [Op.SafeAt])
      -- 15: tiles_per_SM
      let s15 := s14.setReg "tiles_per_SM" .int [] (Tile.scalar (Int.ofNat tps))
      have ⟨hS15, hS15'⟩ := stepStmt_assign_pair "tiles_per_SM" ((Op.add NumericDType.int Broadcast.nil
           (Op.tritonDiv IntegralDType.int Broadcast.nil (Op.ref .int [] "num_tiles")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat numSMs).castNatToInt
               (Op.constInt 0)).intRequire (Op.constNat numSMs).castNatToInt))
           (Op.lt ComparableDType.int Broadcast.nil (Op.ref .int [] "start_pid")
             (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "num_tiles")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat numSMs).castNatToInt
                 (Op.constInt 0)).intRequire (Op.constNat numSMs).castNatToInt))).boolToInt)) s14 m (Tile.scalar (Int.ofNat tps)) (by
        have hNT14 : evalOp (Op.ref .int [] "num_tiles") s14 = some (Tile.scalar (Int.ofNat numTiles)) := by
          simp [evalOp_ref, s14, BlockState.setReg]
        have hSP14 : evalOp (Op.ref .int [] "start_pid") s14 = some (Tile.scalar (Int.ofNat sp)) := by
          simp [evalOp_ref, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg]
        have hReqSM := evalOp_intRequire_ne_zero (Op.constNat numSMs).castNatToInt s14 numSMs (by simp) hSM
        have hDiv := evalOp_truncDiv_nat_scalar _ _ s14 numTiles numSMs hNT14 hReqSM
        have hMod := evalOp_truncMod_nat_scalar _ _ s14 numTiles numSMs hNT14 hReqSM
        have hBool : evalOp (Op.lt ComparableDType.int Broadcast.nil (Op.ref .int [] "start_pid")
            (Op.tritonMod IntegralDType.int Broadcast.nil (Op.ref .int [] "num_tiles")
              ((Op.ne ComparableDType.int Broadcast.nil (Op.constNat numSMs).castNatToInt
                (Op.constInt 0)).intRequire (Op.constNat numSMs).castNatToInt))).boolToInt s14 =
            some ⟨fun _ => if decide (Int.ofNat sp < Int.ofNat (numTiles % numSMs)) then (1 : Int) else 0⟩ :=
          evalOp_boolToInt _ s14 (Tile.scalar (decide (Int.ofNat sp < Int.ofNat (numTiles % numSMs)))) (by
            rw [evalOp_lt_l, hSP14, hMod]; rfl)
        simp only [evalOp_add_l, hDiv, hBool, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro i; cases i
        simp only [Tile.bop, NumericDType.add, Tile.scalar, Broadcast.leftIndex, 
          tps, tilesPerSM, Int.ofNat_eq_natCast, Nat.cast_lt]
        by_cases hlt : sp < numTiles % numSMs <;> simp [hlt]) (by simp [Op.SafeAt])
      -- 16: active_group_m
      let s16 := s15.setReg "active_group_m" .int [] (Tile.scalar (Int.ofNat agm))
      have ⟨hS16, hS16'⟩ := stepStmt_assign_pair "active_group_m" (((Op.lt ComparableDType.int Broadcast.nil (Op.constNat GM).castNatToInt
             (Op.ref .int [] "num_pid_m")).where
           (Op.constNat GM).castNatToInt (Op.ref .int [] "num_pid_m"))) s15 m (Tile.scalar (Int.ofNat agm)) (by
        have hGM15 : evalOp (Op.constNat GM).castNatToInt s15 = some (Tile.scalar (Int.ofNat GM)) := by
          simp
        have hnM15 : evalOp (Op.ref .int [] "num_pid_m") s15 = some (Tile.scalar (Int.ofNat nM)) := by
          simp [evalOp_ref, s15, s14, s13, s12, s11, BlockState.setReg]
        simp only [evalOp_where_l, evalOp_lt_l, hGM15, hnM15, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro i; cases i
        simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, agm,
          Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, Nat.cast_lt, Nat.min_def]
        by_cases hlt : GM < nM
        · simp [hlt, Nat.le_of_lt hlt]
        · by_cases heq : GM = nM
          · simp [heq]
          · simp [hlt, show ¬ (GM ≤ nM) by omega]) (by simp [Op.SafeAt])
      -- 17: num_pid_in_group
      let s17 := s16.setReg "num_pid_in_group" .int [] (Tile.scalar (Int.ofNat npg))
      have ⟨hS17, hS17'⟩ := stepStmt_assign_pair "num_pid_in_group" ((Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "active_group_m")
           (Op.ref .int [] "num_pid_n"))) s16 m (Tile.scalar (Int.ofNat npg)) (by
        simp [-Tile.scalar_eta, s16, s15, s14, s13, s12, BlockState.setReg, Tile.bop, NumericDType.mul,
          Tile.scalar, npg, agm, nN]) (by simp [Op.SafeAt])
      -- 18: lanes_m
      let vLM : Tile .int [BM] := ⟨fun ⟨im, _⟩ => Int.ofNat im.val⟩
      let s18 := s17.setReg "lanes_m" .int [BM] vLM
      have ⟨hS18, hS18'⟩ := stepStmt_assign_pair "lanes_m" ((Op.arange BM).castNatToInt) s17 m vLM (by
        simp; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 19: lanes_n
      let vLN : Tile .int [BN] := ⟨fun ⟨jn, _⟩ => Int.ofNat jn.val⟩
      let s19 := s18.setReg "lanes_n" .int [BN] vLN
      have ⟨hS19, hS19'⟩ := stepStmt_assign_pair "lanes_n" ((Op.arange BN).castNatToInt) s18 m vLN (by
        simp; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 20: offs_k_for_mask
      let vOKM : Tile .int [BK] := ⟨fun ⟨ik, _⟩ => Int.ofNat ik.val⟩
      let s20 := s19.setReg "offs_k_for_mask" .int [BK] vOKM
      have ⟨hS20, hS20'⟩ := stepStmt_assign_pair "offs_k_for_mask" ((Op.arange BK).castNatToInt) s19 m vOKM (by
        simp; apply Tile.ext; intro ⟨ik, u⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- 21: persistent outer loop over tile_ordinal in [0, tps)
      let innerBody : List Stmt :=
        [Stmt.assign .int [BK] "raw_k"
           (Op.add NumericDType.int Broadcast.scalarL
             (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
               (Op.constNat BK).castNatToInt)
             (Op.ref .int [BK] "offs_k_for_mask")),
         Stmt.assign .int [BK] "offs_k"
           ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "raw_k")
               (Op.constNat K).castNatToInt).where
             (Op.ref .int [BK] "raw_k") ((Op.constInt 0).broadcast [BK])),
         Stmt.assign .ptr [BM, BK] "a_ptrs"
           (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
             (Op.add NumericDType.int Broadcast.nil.consL.consR
               (Op.mul NumericDType.int Broadcast.scalarR
                 (Op.expandDim 1 (Op.ref .int [BM] "offs_am")) (Op.constNat sam).castNatToInt)
               (Op.mul NumericDType.int Broadcast.scalarR
                 (Op.expandDim 0 (Op.ref .int [BK] "offs_k")) (Op.constNat sak).castNatToInt)).castIntToNat),
         Stmt.assign .ptr [BK, BN] "b_ptrs"
           (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
             (Op.add NumericDType.int Broadcast.nil.consL.consR
               (Op.mul NumericDType.int Broadcast.scalarR
                 (Op.expandDim 1 (Op.ref .int [BK] "offs_k")) (Op.constNat sbk).castNatToInt)
               (Op.mul NumericDType.int Broadcast.scalarR
                 (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")) (Op.constNat sbn).castNatToInt)).castIntToNat),
         Stmt.assign dt.toTileDType [BM, BK] "a"
           (Op.load dt.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
             (MaskOpt.maskOther
               (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                 (Op.lt ComparableDType.int Broadcast.scalarR
                   (Op.expandDim 0 (Op.ref .int [BK] "offs_k_for_mask"))
                   (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                     (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                       (Op.constNat BK).castNatToInt))))
               ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BM, BK]))),
         Stmt.assign dt.toTileDType [BK, BN] "b"
           (Op.load dt.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
             (MaskOpt.maskOther
               (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                 (Op.lt ComparableDType.int Broadcast.scalarR
                   (Op.expandDim 1 (Op.ref .int [BK] "offs_k_for_mask"))
                   (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                     (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                       (Op.constNat BK).castNatToInt))))
               ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BK, BN]))),
         Stmt.assign .real [BM, BN] "accumulator"
           (Op.dotAcc (batch := []) dt dt .real (Op.ref dt.toTileDType [BM, BK] "a")
             (Op.ref dt.toTileDType [BK, BN] "b") (Op.ref .real [BM, BN] "accumulator"))]
      let outerBody : List Stmt :=
        [Stmt.assign .int [] "tile_id"
           (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "start_pid")
             (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "tile_ordinal")
               (Op.constInt (Int.ofNat numSMs)))),
         Stmt.assign .int [] "group_id"
           (Op.truncDiv Broadcast.nil (Op.ref .int [] "tile_id")
             ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
               (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group"))),
         Stmt.assign .int [] "first_pid_m"
           (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "group_id")
             (Op.ref .int [] "active_group_m")),
         Stmt.assign .int [] "group_size_m"
           ((Op.lt ComparableDType.int Broadcast.nil
               (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
                 (Op.ref .int [] "first_pid_m"))
               (Op.ref .int [] "active_group_m")).where
             (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
               (Op.ref .int [] "first_pid_m"))
             (Op.ref .int [] "active_group_m")),
         Stmt.assign .int [] "pid_m"
           (Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "first_pid_m")
             (Op.truncMod Broadcast.nil (Op.ref .int [] "tile_id")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
                 (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m")))),
         Stmt.assign .int [] "pid_n"
           (Op.truncDiv Broadcast.nil
             (Op.truncMod Broadcast.nil (Op.ref .int [] "tile_id")
               ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
                 (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
             ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
               (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m"))),
         Stmt.assign .int [] "start_m"
           (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m")
             (Op.constInt (Int.ofNat BM))),
         Stmt.assign .int [] "start_n"
           (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n")
             (Op.constInt (Int.ofNat BN))),
         Stmt.assign .int [BM] "offs_cm"
           (Op.add NumericDType.int Broadcast.scalarL (Op.ref .int [] "start_m")
             (Op.ref .int [BM] "lanes_m")),
         Stmt.assign .int [BN] "offs_cn"
           (Op.add NumericDType.int Broadcast.scalarL (Op.ref .int [] "start_n")
             (Op.ref .int [BN] "lanes_n")),
         Stmt.assign .int [BM] "offs_am"
           ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BM] "offs_cm")
               (Op.constNat M).castNatToInt).where
             (Op.ref .int [BM] "offs_cm") ((Op.constInt 0).broadcast [BM])),
         Stmt.assign .int [BN] "offs_bn"
           ((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BN] "offs_cn")
               (Op.constNat N).castNatToInt).where
             (Op.ref .int [BN] "offs_cn") ((Op.constInt 0).broadcast [BN])),
         Stmt.assign .real [BM, BN] "accumulator" (Op.full [BM, BN] (Op.const 0)),
         Stmt.forRangeInt "ki" (Op.constInt (Int.ofNat 0)) (Op.ref .int [] "k_tiles") (Op.constNat 1)
           innerBody,
         Stmt.assign .ptr [BM, BN] "c_ptrs"
           (Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr)
             (Op.add NumericDType.int Broadcast.nil.consL.consR
               (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat scm).castNatToInt
                 (Op.expandDim 1 (Op.ref .int [BM] "offs_am")))
               (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat scn).castNatToInt
                 (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")))).castIntToNat),
         Stmt.assign .bool [BM, BN] "c_mask"
           (Op.boolAnd Broadcast.nil.consL.consR
             (Op.lt ComparableDType.int Broadcast.scalarR
               (Op.expandDim 1 (Op.ref .int [BM] "offs_cm")) (Op.constNat M).castNatToInt)
             (Op.lt ComparableDType.int Broadcast.scalarR
               (Op.expandDim 0 (Op.ref .int [BN] "offs_cn")) (Op.constNat N).castNatToInt)),
         Stmt.assign dt.toTileDType [BM, BN] "c"
           (Op.castFloat .real dt
             (Op.withPrecision .real IndexComputePrecision.fp32 (Op.ref .real [BM, BN] "accumulator"))),
         Stmt.store dt.toTileDType [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
           (Op.ref dt.toTileDType [BM, BN] "c") (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))]
      let OuterInv (_ : Nat) (stx : BlockState) : Prop :=
        stx.regs .int [] "start_pid" = some (Tile.scalar (Int.ofNat sp)) ∧
        stx.regs .int [] "num_pid_m" = some (Tile.scalar (Int.ofNat nM)) ∧
        stx.regs .int [] "k_tiles" = some (Tile.scalar (Int.ofNat nK)) ∧
        stx.regs .int [] "active_group_m" = some (Tile.scalar (Int.ofNat agm)) ∧
        stx.regs .int [] "num_pid_in_group" = some (Tile.scalar (Int.ofNat npg)) ∧
        stx.regs .int [BM] "lanes_m" = some vLM ∧
        stx.regs .int [BN] "lanes_n" = some vLN ∧
        stx.regs .int [BK] "offs_k_for_mask" = some vOKM
      have hOuterInv0 : OuterInv 0 s20 := by
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
          simp [s20, s19, s18, s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3,
            s2, s1, BlockState.setReg]
      have hOuterStep : ∀ (ord : Nat) (stx : BlockState) (mCur : RegionName → Nat → MemCell),
          ord < tps → OuterInv ord stx →
          (∀ r o, readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM numSMs gridSMs idx (r, o) →
            mCur r o = stx.mem r o) →
          ∃ stx' stxM',
            stepStmts outerBody (stx.setReg "tile_ordinal" .int [] (Tile.scalar (Int.ofNat ord))) = some stx' ∧
            stepStmts outerBody ({ stx with mem := mCur }.setReg "tile_ordinal" .int [] (Tile.scalar (Int.ofNat ord))) = some stxM' ∧
            BlockState.WriteWithin (ownTile c_ptr M N scm scn BM BN GM numSMs sp ord) stx stx' ∧
            BlockState.WriteWithin (ownTile c_ptr M N scm scn BM BN GM numSMs sp ord) { stx with mem := mCur } stxM' ∧
            stxM'.regs = stx'.regs ∧ stxM'.pids = stx'.pids ∧
            stxM'.numPids = stx'.numPids ∧ stxM'.undef = stx'.undef ∧
            OuterInv (ord + 1) stx' ∧
            (∀ r o, ownTile c_ptr M N scm scn BM BN GM numSMs sp ord (r, o) → stxM'.mem r o = stx'.mem r o) := by
        intro ord stx mCur hord hOI hAgCur
        rcases hOI with ⟨hsp_r, hnM_r, hnK_r, hagm_r, hnpg_r, hLM_r, hLN_r, hOKM_r⟩
        let tid := sp + ord * numSMs
        have htidLt : tid < numTiles := persistent_tid_lt hSM hspLtSM hord
        let gid := tid / npg
        let fpm := gid * agm
        let gsm := min (nM - fpm) agm
        let pm := swizzleM1 nM nN agm tid
        let pn := swizzleN nM nN agm tid
        obtain ⟨hnpgPos, hfpmLt, hgsmPos, _⟩ := swizzle_group_bounds hNN hagmPos htidLt
        let o0 := stx.setReg "tile_ordinal" .int [] (Tile.scalar (Int.ofNat ord))
        -- o1: tile_id
        let o1 := o0.setReg "tile_id" .int [] (Tile.scalar (Int.ofNat tid))
        have ⟨hO1, hO1'⟩ := stepStmt_assign_pair "tile_id" ((Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "start_pid")
              (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "tile_ordinal")
                (Op.constInt (Int.ofNat numSMs))))) o0 mCur (Tile.scalar (Int.ofNat tid)) (by
          have hsp0 : evalOp (Op.ref .int [] "start_pid") o0 = some (Tile.scalar (Int.ofNat sp)) := by
            simp [evalOp_ref, o0, BlockState.setReg, hsp_r]
          have hord0 : evalOp (Op.ref .int [] "tile_ordinal") o0 = some (Tile.scalar (Int.ofNat ord)) := by
            simp [evalOp_ref, o0, BlockState.setReg]
          simp only [evalOp_add_l, evalOp_mul_l, hsp0, hord0, evalOp_constInt_l, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro i; cases i; rfl) (by simp [Op.SafeAt])
        -- o2: group_id
        let o2 := o1.setReg "group_id" .int [] (Tile.scalar (Int.ofNat gid))
        have ⟨hO2, hO2'⟩ := stepStmt_assign_pair "group_id" ((Op.truncDiv Broadcast.nil (Op.ref .int [] "tile_id")
              ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
                (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))) o1 mCur (Tile.scalar (Int.ofNat gid))
          (evalOp_truncDiv_nat_scalar _ _ o1 tid npg
            (by simp [evalOp_ref, o1, BlockState.setReg])
            (evalOp_intRequire_ne_zero _ o1 npg
              (by simp [evalOp_ref, o1, o0, BlockState.setReg, hnpg_r]) hnpgPos))
          (by simp [Op.SafeAt])
        -- o3: first_pid_m
        let o3 := o2.setReg "first_pid_m" .int [] (Tile.scalar (Int.ofNat fpm))
        have ⟨hO3, hO3'⟩ := stepStmt_assign_pair "first_pid_m" ((Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "group_id")
              (Op.ref .int [] "active_group_m"))) o2 mCur (Tile.scalar (Int.ofNat fpm)) (by
          simp [-Tile.scalar_eta, o2, o1, o0, BlockState.setReg, hagm_r, Tile.bop, NumericDType.mul,
            Tile.scalar, fpm, gid]) (by simp [Op.SafeAt])
        -- o4: group_size_m
        let o4 := o3.setReg "group_size_m" .int [] (Tile.scalar (Int.ofNat gsm))
        have ⟨hO4, hO4'⟩ := stepStmt_assign_pair "group_size_m" (((Op.lt ComparableDType.int Broadcast.nil
                (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
                  (Op.ref .int [] "first_pid_m"))
                (Op.ref .int [] "active_group_m")).where
              (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
                (Op.ref .int [] "first_pid_m"))
              (Op.ref .int [] "active_group_m"))) o3 mCur (Tile.scalar (Int.ofNat gsm)) (by
          have hSub : evalOp (Op.sub NumericDType.int Broadcast.nil (Op.ref .int [] "num_pid_m")
              (Op.ref .int [] "first_pid_m")) o3 = some (Tile.scalar (Int.ofNat (nM - fpm))) := by
            have hnM3 : evalOp (Op.ref .int [] "num_pid_m") o3 = some (Tile.scalar (Int.ofNat nM)) := by
              simp [evalOp_ref, o3, o2, o1, o0, BlockState.setReg, hnM_r]
            have hfpm3 : evalOp (Op.ref .int [] "first_pid_m") o3 = some (Tile.scalar (Int.ofNat fpm)) := by
              simp [evalOp_ref, o3, BlockState.setReg]
            simp only [evalOp_sub, hnM3, hfpm3]
            apply congrArg some; apply Tile.ext; intro i; cases i
            simp only [Tile.bop, NumericDType.sub, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
            exact (Int.ofNat_sub (Nat.le_of_lt hfpmLt)).symm
          have hagm3 : evalOp (Op.ref .int [] "active_group_m") o3 = some (Tile.scalar (Int.ofNat agm)) := by
            simp [evalOp_ref, o3, o2, o1, o0, BlockState.setReg, hagm_r]
          simp only [evalOp_where_l, evalOp_lt_l, hSub, hagm3, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro i; cases i
          simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, gsm,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, Nat.cast_lt, Nat.min_def]
          by_cases hlt : nM - fpm < agm
          · simp [hlt, Nat.le_of_lt hlt]
          · by_cases heq : nM - fpm = agm
            · simp [heq]
            · simp [hlt, show ¬ (nM - fpm ≤ agm) by omega]) (by simp [Op.SafeAt])
        -- o5: pid_m
        let o5 := o4.setReg "pid_m" .int [] (Tile.scalar (Int.ofNat pm))
        have ⟨hO5, hO5'⟩ := stepStmt_assign_pair "pid_m" ((Op.add NumericDType.int Broadcast.nil (Op.ref .int [] "first_pid_m")
              (Op.truncMod Broadcast.nil (Op.ref .int [] "tile_id")
                ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
                  (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m"))))) o4 mCur (Tile.scalar (Int.ofNat pm)) (by
          have hMod := evalOp_truncMod_nat_scalar (Op.ref .int [] "tile_id") _ o4 tid gsm
            (by simp [evalOp_ref, o4, o3, o2, o1, BlockState.setReg])
            (evalOp_intRequire_ne_zero (Op.ref .int [] "group_size_m") o4 gsm (by simp [evalOp_ref, o4, BlockState.setReg]) hgsmPos)
          have hfpm4 : evalOp (Op.ref .int [] "first_pid_m") o4 = some (Tile.scalar (Int.ofNat fpm)) := by
            simp [evalOp_ref, o4, o3, BlockState.setReg]
          simp only [evalOp_add_l, hfpm4, hMod, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro i; cases i
          simp only [Tile.bop, NumericDType.add, Tile.scalar, Broadcast.leftIndex,
            Broadcast.rightIndex, pm, swizzleM1, fpm, gid, npg, gsm, nM, nN, agm]; rfl)
          (by simp [Op.SafeAt])
        -- o6: pid_n
        let o6 := o5.setReg "pid_n" .int [] (Tile.scalar (Int.ofNat pn))
        have ⟨hO6, hO6'⟩ := stepStmt_assign_pair "pid_n" ((Op.truncDiv Broadcast.nil
              (Op.truncMod Broadcast.nil (Op.ref .int [] "tile_id")
                ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "num_pid_in_group")
                  (Op.constInt 0)).intRequire (Op.ref .int [] "num_pid_in_group")))
              ((Op.ne ComparableDType.int Broadcast.nil (Op.ref .int [] "group_size_m")
                (Op.constInt 0)).intRequire (Op.ref .int [] "group_size_m")))) o5 mCur (Tile.scalar (Int.ofNat pn))
          (evalOp_truncDiv_nat_scalar _ _ o5 (tid % npg) gsm
            (evalOp_truncMod_nat_scalar _ _ o5 tid npg
              (by simp [evalOp_ref, o5, o4, o3, o2, o1, BlockState.setReg])
              (evalOp_intRequire_ne_zero _ o5 npg
                (by simp [evalOp_ref, o5, o4, o3, o2, o1, o0, BlockState.setReg, hnpg_r]) hnpgPos))
            (evalOp_intRequire_ne_zero _ o5 gsm
              (by simp [evalOp_ref, o5, o4, BlockState.setReg]) hgsmPos))
          (by simp [Op.SafeAt])
        -- o7: start_m
        let o7 := o6.setReg "start_m" .int [] (Tile.scalar (Int.ofNat (pm * BM)))
        have ⟨hO7, hO7'⟩ := stepStmt_assign_pair "start_m" ((Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_m")
              (Op.constInt (Int.ofNat BM)))) o6 mCur (Tile.scalar (Int.ofNat (pm * BM))) (by
          simp [-Tile.scalar_eta, o6, o5, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar])
          (by simp [Op.SafeAt])
        -- o8: start_n
        let o8 := o7.setReg "start_n" .int [] (Tile.scalar (Int.ofNat (pn * BN)))
        have ⟨hO8, hO8'⟩ := stepStmt_assign_pair "start_n" ((Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "pid_n")
              (Op.constInt (Int.ofNat BN)))) o7 mCur (Tile.scalar (Int.ofNat (pn * BN))) (by
          simp [-Tile.scalar_eta, o7, o6, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar])
          (by simp [Op.SafeAt])
        -- o9: offs_cm
        let vOCM : Tile .int [BM] := ⟨fun ⟨im, _⟩ => Int.ofNat (pm * BM + im.val)⟩
        let o9 := o8.setReg "offs_cm" .int [BM] vOCM
        have ⟨hO9, hO9'⟩ := stepStmt_assign_pair "offs_cm" ((Op.add NumericDType.int Broadcast.scalarL (Op.ref .int [] "start_m")
              (Op.ref .int [BM] "lanes_m"))) o8 mCur vOCM (by
          have hSM8 : evalOp (Op.ref .int [] "start_m") o8 = some (Tile.scalar (Int.ofNat (pm * BM))) := by
            simp [evalOp_ref, o8, o7, BlockState.setReg]
          have hLM8 : evalOp (Op.ref .int [BM] "lanes_m") o8 = some vLM := by
            simp [evalOp_ref, o8, o7, o6, o5, o4, o3, o2, o1, o0, BlockState.setReg, hLM_r]
          simp only [evalOp_add_l, hSM8, hLM8, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl) (by simp [Op.SafeAt])
        -- o10: offs_cn
        let vOCN : Tile .int [BN] := ⟨fun ⟨jn, _⟩ => Int.ofNat (pn * BN + jn.val)⟩
        let o10 := o9.setReg "offs_cn" .int [BN] vOCN
        have ⟨hO10, hO10'⟩ := stepStmt_assign_pair "offs_cn" ((Op.add NumericDType.int Broadcast.scalarL (Op.ref .int [] "start_n")
              (Op.ref .int [BN] "lanes_n"))) o9 mCur vOCN (by
          have hSN9 : evalOp (Op.ref .int [] "start_n") o9 = some (Tile.scalar (Int.ofNat (pn * BN))) := by
            simp [evalOp_ref, o9, o8, BlockState.setReg]
          have hLN9 : evalOp (Op.ref .int [BN] "lanes_n") o9 = some vLN := by
            simp [evalOp_ref, o9, o8, o7, o6, o5, o4, o3, o2, o1, o0, BlockState.setReg, hLN_r]
          simp only [evalOp_add_l, hSN9, hLN9, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl) (by simp [Op.SafeAt])
        -- o11: offs_am
        let vOAM : Tile .int [BM] :=
          ⟨fun ⟨im, _⟩ => Int.ofNat (if pm * BM + im.val < M then pm * BM + im.val else 0)⟩
        let o11 := o10.setReg "offs_am" .int [BM] vOAM
        have ⟨hO11, hO11'⟩ := stepStmt_assign_pair "offs_am" (((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BM] "offs_cm")
                (Op.constNat M).castNatToInt).where
              (Op.ref .int [BM] "offs_cm") ((Op.constInt 0).broadcast [BM]))) o10 mCur vOAM (by
          have hOCM10 : evalOp (Op.ref .int [BM] "offs_cm") o10 = some vOCM := by
            simp [evalOp_ref, o10, o9, BlockState.setReg]
          have hMc : evalOp (Op.constNat M).castNatToInt o10 = some (Tile.scalar (Int.ofNat M)) := by
            simp
          simp only [evalOp_where_l, evalOp_lt_l, evalOp_broadcast, hOCM10, hMc, evalOp_constInt_l,
            Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u
          simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, vOCM, vOAM,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, Nat.cast_lt]
          by_cases hlt : pm * BM + im.val < M <;> simp [hlt]) (by simp [Op.SafeAt])
        -- o12: offs_bn
        let vOBN : Tile .int [BN] :=
          ⟨fun ⟨jn, _⟩ => Int.ofNat (if pn * BN + jn.val < N then pn * BN + jn.val else 0)⟩
        let o12 := o11.setReg "offs_bn" .int [BN] vOBN
        have ⟨hO12, hO12'⟩ := stepStmt_assign_pair "offs_bn" (((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BN] "offs_cn")
                (Op.constNat N).castNatToInt).where
              (Op.ref .int [BN] "offs_cn") ((Op.constInt 0).broadcast [BN]))) o11 mCur vOBN (by
          have hOCN11 : evalOp (Op.ref .int [BN] "offs_cn") o11 = some vOCN := by
            simp [evalOp_ref, o11, o10, BlockState.setReg]
          have hNc : evalOp (Op.constNat N).castNatToInt o11 = some (Tile.scalar (Int.ofNat N)) := by
            simp
          simp only [evalOp_where_l, evalOp_lt_l, evalOp_broadcast, hOCN11, hNc, evalOp_constInt_l,
            Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u
          simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, vOCN, vOBN,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, Nat.cast_lt]
          by_cases hlt : pn * BN + jn.val < N <;> simp [hlt]) (by simp [Op.SafeAt])
        -- o13: accumulator
        let vAcc0 : Tile .real [BM, BN] := ⟨fun _ => (0 : ℝ)⟩
        let o13 := o12.setReg "accumulator" .real [BM, BN] vAcc0
        have ⟨hO13, hO13'⟩ := stepStmt_assign_pair "accumulator" (Op.full [BM, BN] (Op.const 0)) o12 mCur
          vAcc0 (by simp; rfl) (by simp [Op.SafeAt])
        -- o14: inner K-loop
        let InnerInv (_ : Nat) (stI : BlockState) : Prop :=
          OuterInv ord stI ∧
          stI.regs .int [BM] "offs_cm" = some vOCM ∧
          stI.regs .int [BN] "offs_cn" = some vOCN ∧
          stI.regs .int [BM] "offs_am" = some vOAM ∧
          stI.regs .int [BN] "offs_bn" = some vOBN ∧
          (∃ vAcc, stI.regs .real [BM, BN] "accumulator" = some vAcc)
        have hInnerInv0 : InnerInv 0 o13 := by
          refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ⟨vAcc0, ?_⟩⟩ <;>
            simp [o13, o12, o11, o10, o9, o8, o7, o6, o5, o4, o3, o2, o1, o0, BlockState.setReg,
              hsp_r, hnM_r, hnK_r, hagm_r, hnpg_r, hLM_r, hLN_r, hOKM_r]
        have hInnerStep : ∀ (ki : Nat) (stI : BlockState), ki < nK → InnerInv ki stI →
            ∃ stI', stepStmts innerBody (stI.setReg "ki" .int [] (Tile.scalar (Int.ofNat ki))) = some stI' ∧
              stI'.mem = stI.mem ∧ InnerInv (ki + 1) stI' ∧
              ∀ m', (∀ r o, readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM numSMs gridSMs idx (r, o) →
                m' r o = stI.mem r o) →
                stepStmts innerBody ({ stI with mem := m' }.setReg "ki" .int [] (Tile.scalar (Int.ofNat ki))) =
                  some { stI' with mem := m' } := by
          intro ki stI _ hII
          rcases hII with ⟨⟨hsp_i, hnM_i, hnK_i, hagm_i, hnpg_i, hLM_i, hLN_i, hOKM_i⟩,
            hOCM_i, hOCN_i, hOAM_i, hOBN_i, ⟨vAcc, hAcc_i⟩⟩
          let t0 := stI.setReg "ki" .int [] (Tile.scalar (Int.ofNat ki))
          -- i1: raw_k
          let vRK : Tile .int [BK] := ⟨fun ⟨ik, _⟩ => Int.ofNat (ki * BK + ik.val)⟩
          let t1 := t0.setReg "raw_k" .int [BK] vRK
          have hI1 := stepStmt_assign_forall "raw_k" ((Op.add NumericDType.int Broadcast.scalarL
                 (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                   (Op.constNat BK).castNatToInt)
                 (Op.ref .int [BK] "offs_k_for_mask"))) t0 vRK (by
            have hki0 : evalOp (Op.ref .int [] "ki") t0 = some (Tile.scalar (Int.ofNat ki)) := by
              simp [evalOp_ref, t0, BlockState.setReg]
            have hBKc : evalOp (Op.constNat BK).castNatToInt t0 = some (Tile.scalar (Int.ofNat BK)) := by
              simp
            have hOKM0 : evalOp (Op.ref .int [BK] "offs_k_for_mask") t0 = some vOKM := by
              simp [evalOp_ref, t0, BlockState.setReg, hOKM_i]
            simp only [evalOp_add_l, evalOp_mul_l, hki0, hBKc, hOKM0, Option.bind_some]
            apply congrArg some; apply Tile.ext; intro ⟨ik, u⟩; cases u; rfl) (by simp [Op.SafeAt])
          -- i2: offs_k
          let vOK : Tile .int [BK] :=
            ⟨fun ⟨ik, _⟩ => Int.ofNat (if ki * BK + ik.val < K then ki * BK + ik.val else 0)⟩
          let t2 := t1.setReg "offs_k" .int [BK] vOK
          have hI2 := stepStmt_assign_forall "offs_k" (((Op.lt ComparableDType.int Broadcast.scalarR (Op.ref .int [BK] "raw_k")
                   (Op.constNat K).castNatToInt).where
                 (Op.ref .int [BK] "raw_k") ((Op.constInt 0).broadcast [BK]))) t1 vOK (by
            have hRK1 : evalOp (Op.ref .int [BK] "raw_k") t1 = some vRK := by
              simp [evalOp_ref, t1, BlockState.setReg]
            have hKc : evalOp (Op.constNat K).castNatToInt t1 = some (Tile.scalar (Int.ofNat K)) := by
              simp
            simp only [evalOp_where_l, evalOp_lt_l, evalOp_broadcast, hRK1, hKc, evalOp_constInt_l,
              Option.bind_some]
            apply congrArg some; apply Tile.ext; intro ⟨ik, u⟩; cases u
            simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, vRK, vOK,
              Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, Nat.cast_lt]
            by_cases hlt : ki * BK + ik.val < K <;> simp [hlt]) (by simp [Op.SafeAt])
          -- i3: a_ptrs
          let vAP : Tile .ptr [BM, BK] :=
            ⟨fun ⟨im, ⟨ik, _⟩⟩ => (a_ptr,
              (if pm * BM + im.val < M then pm * BM + im.val else 0) * sam +
              (if ki * BK + ik.val < K then ki * BK + ik.val else 0) * sak)⟩
          let t3 := t2.setReg "a_ptrs" .ptr [BM, BK] vAP
          have hI3 := stepStmt_assign_forall "a_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr)
                 (Op.add NumericDType.int Broadcast.nil.consL.consR
                   (Op.mul NumericDType.int Broadcast.scalarR
                     (Op.expandDim 1 (Op.ref .int [BM] "offs_am")) (Op.constNat sam).castNatToInt)
                   (Op.mul NumericDType.int Broadcast.scalarR
                     (Op.expandDim 0 (Op.ref .int [BK] "offs_k")) (Op.constNat sak).castNatToInt)).castIntToNat)) t2 vAP (by
            have hOAM2 : evalOp (Op.ref .int [BM] "offs_am") t2 = some vOAM := by
              simp [evalOp_ref, t2, t1, t0, BlockState.setReg, hOAM_i]
            have hOK2 : evalOp (Op.ref .int [BK] "offs_k") t2 = some vOK := by
              simp [evalOp_ref, t2, BlockState.setReg]
            have hsamc : evalOp (Op.constNat sam).castNatToInt t2 = some (Tile.scalar (Int.ofNat sam)) := by
              simp
            have hsakc : evalOp (Op.constNat sak).castNatToInt t2 = some (Tile.scalar (Int.ofNat sak)) := by
              simp
            simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_castIntToNat_l, evalOp_add_l,
              evalOp_mul_l, evalOp_expandDim_1, evalOp_expandDim_0, hOAM2, hOK2, hsamc, hsakc,
              Option.bind_some]
            apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
            simp only [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vOAM, vOK, vAP,
              Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
            congr 1; simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]) (by simp [Op.SafeAt])
          -- i4: b_ptrs
          let vBP : Tile .ptr [BK, BN] :=
            ⟨fun ⟨ik, ⟨jn, _⟩⟩ => (b_ptr,
              (if ki * BK + ik.val < K then ki * BK + ik.val else 0) * sbk +
              (if pn * BN + jn.val < N then pn * BN + jn.val else 0) * sbn)⟩
          let t4 := t3.setReg "b_ptrs" .ptr [BK, BN] vBP
          have hI4 := stepStmt_assign_forall "b_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr)
                 (Op.add NumericDType.int Broadcast.nil.consL.consR
                   (Op.mul NumericDType.int Broadcast.scalarR
                     (Op.expandDim 1 (Op.ref .int [BK] "offs_k")) (Op.constNat sbk).castNatToInt)
                   (Op.mul NumericDType.int Broadcast.scalarR
                     (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")) (Op.constNat sbn).castNatToInt)).castIntToNat)) t3 vBP (by
            have hOK3 : evalOp (Op.ref .int [BK] "offs_k") t3 = some vOK := by
              simp [evalOp_ref, t3, t2, BlockState.setReg]
            have hOBN3 : evalOp (Op.ref .int [BN] "offs_bn") t3 = some vOBN := by
              simp [evalOp_ref, t3, t2, t1, t0, BlockState.setReg, hOBN_i]
            have hsbkc : evalOp (Op.constNat sbk).castNatToInt t3 = some (Tile.scalar (Int.ofNat sbk)) := by
              simp
            have hsbnc : evalOp (Op.constNat sbn).castNatToInt t3 = some (Tile.scalar (Int.ofNat sbn)) := by
              simp
            simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_castIntToNat_l, evalOp_add_l,
              evalOp_mul_l, evalOp_expandDim_1, evalOp_expandDim_0, hOK3, hOBN3, hsbkc, hsbnc,
              Option.bind_some]
            apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
            simp only [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vOK, vOBN, vBP,
              Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
            congr 1; simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]) (by simp [Op.SafeAt])
          -- i5: load a
          have hAP4 : evalOp (Op.ref .ptr [BM, BK] "a_ptrs") t4 = some vAP := by
            simp [evalOp_ref, t4, t3, BlockState.setReg]
          have hMKA4 : evalOp (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
              (Op.lt ComparableDType.int Broadcast.scalarR
                (Op.expandDim 0 (Op.ref .int [BK] "offs_k_for_mask"))
                (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                    (Op.constNat BK).castNatToInt)))) t4 =
              some ⟨fun ⟨_, ⟨ik, _⟩⟩ => decide (ki * BK + ik.val < K)⟩ := by
            have hOKM4 : evalOp (Op.ref .int [BK] "offs_k_for_mask") t4 = some vOKM := by
              simp [evalOp_ref, t4, t3, t2, t1, t0, BlockState.setReg, hOKM_i]
            have hki4 : evalOp (Op.ref .int [] "ki") t4 = some (Tile.scalar (Int.ofNat ki)) := by
              simp [evalOp_ref, t4, t3, t2, t1, t0, BlockState.setReg]
            have hKc : evalOp (Op.constNat K).castNatToInt t4 = some (Tile.scalar (Int.ofNat K)) := by
              simp
            have hBKc : evalOp (Op.constNat BK).castNatToInt t4 = some (Tile.scalar (Int.ofNat BK)) := by
              simp
            simp only [evalOp_remap_l, evalOp_lt_l, evalOp_sub, evalOp_mul_l, evalOp_expandDim_0,
              hOKM4, hki4, hKc, hBKc, Option.bind_some]
            apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
            change decide ((ik.val : Int) < (K : Int) - (ki : Int) * (BK : Int)) = decide (ki * BK + ik.val < K)
            rw [← Int.natCast_mul, decide_eq_decide]; generalize ki * BK = baseK; constructor <;> intro h <;> omega
          obtain ⟨vA, hLoadA, hLoadAM⟩ := evalOp_load_ptr_maskOther_forall (dt := dt.toTileDType)
            (Op.ref .ptr [BM, BK] "a_ptrs")
            (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
              (Op.lt ComparableDType.int Broadcast.scalarR
                (Op.expandDim 0 (Op.ref .int [BK] "offs_k_for_mask"))
                (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                    (Op.constNat BK).castNatToInt))))
            ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BM, BK]) .zero
            (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM numSMs gridSMs idx) t4 vAP _ _
            (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
            (safeAt_broadcast_castFloat_const dt 0.0 [BM, BK] _ _)
            hAP4 hMKA4 (evalOp_broadcast_castFloat_const dt 0.0 [BM, BK] t4)
            (by
              intro ⟨im, ⟨ik, u⟩⟩ hact; cases u
              have hlt : ki * BK + ik.val < K := of_decide_eq_true hact
              exact ⟨ord, hord, Or.inl ⟨rfl, im, ki * BK + ik.val, hlt, by simp [vAP, hlt, pm, tid, sp, agm, nM, nN]⟩⟩)
          let t5 := t4.setReg "a" dt.toTileDType [BM, BK] vA
          -- i6: load b
          have hBP5 : evalOp (Op.ref .ptr [BK, BN] "b_ptrs") t5 = some vBP := by
            simp [evalOp_ref, t5, t4, BlockState.setReg]
          have hMKB5 : evalOp (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
              (Op.lt ComparableDType.int Broadcast.scalarR
                (Op.expandDim 1 (Op.ref .int [BK] "offs_k_for_mask"))
                (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                    (Op.constNat BK).castNatToInt)))) t5 =
              some ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (ki * BK + ik.val < K)⟩ := by
            have hOKM5 : evalOp (Op.ref .int [BK] "offs_k_for_mask") t5 = some vOKM := by
              simp [evalOp_ref, t5, t4, t3, t2, t1, t0, BlockState.setReg, hOKM_i]
            have hki5 : evalOp (Op.ref .int [] "ki") t5 = some (Tile.scalar (Int.ofNat ki)) := by
              simp [evalOp_ref, t5, t4, t3, t2, t1, t0, BlockState.setReg]
            have hKc : evalOp (Op.constNat K).castNatToInt t5 = some (Tile.scalar (Int.ofNat K)) := by
              simp
            have hBKc : evalOp (Op.constNat BK).castNatToInt t5 = some (Tile.scalar (Int.ofNat BK)) := by
              simp
            simp only [evalOp_remap_l, evalOp_lt_l, evalOp_sub, evalOp_mul_l, evalOp_expandDim_1,
              hOKM5, hki5, hKc, hBKc, Option.bind_some]
            apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
            change decide ((ik.val : Int) < (K : Int) - (ki : Int) * (BK : Int)) = decide (ki * BK + ik.val < K)
            rw [← Int.natCast_mul, decide_eq_decide]; generalize ki * BK = baseK; constructor <;> intro h <;> omega
          obtain ⟨vB, hLoadB, hLoadBM⟩ := evalOp_load_ptr_maskOther_forall (dt := dt.toTileDType)
            (Op.ref .ptr [BK, BN] "b_ptrs")
            (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
              (Op.lt ComparableDType.int Broadcast.scalarR
                (Op.expandDim 1 (Op.ref .int [BK] "offs_k_for_mask"))
                (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                  (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                    (Op.constNat BK).castNatToInt))))
            ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BK, BN]) .zero
            (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM numSMs gridSMs idx) t5 vBP _ _
            (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
            (safeAt_broadcast_castFloat_const dt 0.0 [BK, BN] _ _)
            hBP5 hMKB5 (evalOp_broadcast_castFloat_const dt 0.0 [BK, BN] t5)
            (by
              intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
              have hlt : ki * BK + ik.val < K := of_decide_eq_true hact
              exact ⟨ord, hord, Or.inr ⟨rfl, jn, ki * BK + ik.val, hlt, by simp [vBP, hlt, pn, tid, sp, agm, nM, nN]⟩⟩)
          let t6 := t5.setReg "b" dt.toTileDType [BK, BN] vB
          -- i7: accumulator = dotAcc(a, b, accumulator)
          have hA6 : evalOp (Op.ref dt.toTileDType [BM, BK] "a") t6 = some vA := by
            simp [evalOp_ref, t6, t5, BlockState.setReg]
          have hB6 : evalOp (Op.ref dt.toTileDType [BK, BN] "b") t6 = some vB := by
            simp [evalOp_ref, t6, BlockState.setReg]
          have hAcc6 : evalOp (Op.ref .real [BM, BN] "accumulator") t6 = some vAcc := by
            simp [evalOp_ref, t6, t5, t4, t3, t2, t1, t0, BlockState.setReg, hAcc_i]
          have hDot : ∃ vAcc', evalOp (Op.dotAcc (batch := []) dt dt .real
              (Op.ref dt.toTileDType [BM, BK] "a") (Op.ref dt.toTileDType [BK, BN] "b")
              (Op.ref .real [BM, BN] "accumulator")) t6 = some vAcc' :=
            evalOp_dotAcc_2d_some dt dt .real hA6 hB6 hAcc6
          obtain ⟨vAcc', hvAcc'⟩ := hDot
          let t7 := t6.setReg "accumulator" .real [BM, BN] vAcc'
          have hI7 := stepStmt_assign_forall "accumulator" ((Op.dotAcc (batch := []) dt dt .real (Op.ref dt.toTileDType [BM, BK] "a")
                 (Op.ref dt.toTileDType [BK, BN] "b") (Op.ref .real [BM, BN] "accumulator"))) t6 vAcc' hvAcc'
            (by rw [safeAt_dotAcc]; simp [Op.SafeAt])
          have hII' : InnerInv (ki + 1) t7 := by
            refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ⟨vAcc', ?_⟩⟩ <;>
              simp [t7, t6, t5, t4, t3, t2, t1, t0, BlockState.setReg,
                hsp_i, hnM_i, hnK_i, hagm_i, hnpg_i, hLM_i, hLN_i, hOKM_i, hOCM_i, hOCN_i, hOAM_i, hOBN_i]
          refine ⟨t7, ?_, rfl, hII', ?_⟩
          · have hI5 : stepStmt (Stmt.assign dt.toTileDType [BM, BK] "a" (Op.load dt.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.lt ComparableDType.int Broadcast.scalarR
                    (Op.expandDim 0 (Op.ref .int [BK] "offs_k_for_mask"))
                    (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                        (Op.constNat BK).castNatToInt))))
                ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BM, BK])))) t4 = some t5 := by
              rw [stepStmt]; simp [hLoadA, t5]
            have hI6 : stepStmt (Stmt.assign dt.toTileDType [BK, BN] "b" (Op.load dt.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.lt ComparableDType.int Broadcast.scalarR
                    (Op.expandDim 1 (Op.ref .int [BK] "offs_k_for_mask"))
                    (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                        (Op.constNat BK).castNatToInt))))
                ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BK, BN])))) t5 = some t6 := by
              rw [stepStmt]; simp [hLoadB, t6]
            rw [stepStmts.cons_some hI1.1, stepStmts.cons_some hI2.1,
                stepStmts.cons_some hI3.1, stepStmts.cons_some hI4.1]
            erw [stepStmts.cons_some hI5, stepStmts.cons_some hI6]
            erw [stepStmts.cons_some hI7.1]; exact stepStmts.nil
          · intro m' hAg'
            have hI5' : stepStmt (Stmt.assign dt.toTileDType [BM, BK] "a" (Op.load dt.toTileDType (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                  (Op.lt ComparableDType.int Broadcast.scalarR
                    (Op.expandDim 0 (Op.ref .int [BK] "offs_k_for_mask"))
                    (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                        (Op.constNat BK).castNatToInt))))
                ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BM, BK])))) { t4 with mem := m' } =
                some { t5 with mem := m' } := by
              rw [stepStmt]; simp [hLoadAM m' hAg', t5]; rfl
            have hI6' : stepStmt (Stmt.assign dt.toTileDType [BK, BN] "b" (Op.load dt.toTileDType (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
              (MaskOpt.maskOther
                (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                  (Op.lt ComparableDType.int Broadcast.scalarR
                    (Op.expandDim 1 (Op.ref .int [BK] "offs_k_for_mask"))
                    (Op.sub NumericDType.int Broadcast.nil (Op.constNat K).castNatToInt
                      (Op.mul NumericDType.int Broadcast.nil (Op.ref .int [] "ki")
                        (Op.constNat BK).castNatToInt))))
                ((Op.castFloat .real dt (Op.const 0.0)).broadcast [BK, BN])))) { t5 with mem := m' } =
                some { t6 with mem := m' } := by
              rw [stepStmt]; simp [hLoadBM m' hAg', t6]; rfl
            have hT0m : ({ stI with mem := m' }.setReg "ki" .int [] (Tile.scalar (Int.ofNat ki))) =
                { t0 with mem := m' } := rfl
            rw [hT0m, stepStmts.cons_some (hI1.2 m'), stepStmts.cons_some (hI2.2 m'),
                stepStmts.cons_some (hI3.2 m'), stepStmts.cons_some (hI4.2 m')]
            erw [stepStmts.cons_some hI5', stepStmts.cons_some hI6']
            erw [stepStmts.cons_some (hI7.2 m')]; exact stepStmts.nil
        obtain ⟨oInner, hInner, hInnerMem, hInnerInv, hInnerM⟩ :=
          stepForRangeIntAux_readonly "ki" innerBody
            (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM numSMs gridSMs idx)
            InnerInv nK hInnerStep 0 o13 (Nat.zero_le _) hInnerInv0
        rcases hInnerInv with ⟨hOI_l, hOCM_l, hOCN_l, hOAM_l, hOBN_l, ⟨vAccF, hAcc_l⟩⟩
        have hInnerStmt : stepStmt (Stmt.forRangeInt "ki" (Op.constInt (Int.ofNat 0))
            (Op.ref .int [] "k_tiles") (Op.constNat 1) innerBody) o13 = some oInner := by
          rw [stepStmt]
          have hKT : evalOp (Op.ref .int [] "k_tiles") o13 = some (Tile.scalar (Int.ofNat nK)) := by
            simp [evalOp_ref, o13, o12, o11, o10, o9, o8, o7, o6, o5, o4, o3, o2, o1, o0,
              BlockState.setReg, hnK_r]
          simp only [evalOp_constInt_l, evalOp_constNat, hKT, Tile.scalar]
          exact hInner
        have hInnerStmt' : stepStmt (Stmt.forRangeInt "ki" (Op.constInt (Int.ofNat 0))
            (Op.ref .int [] "k_tiles") (Op.constNat 1) innerBody) { o13 with mem := mCur } =
            some { oInner with mem := mCur } := by
          rw [stepStmt]
          have hKT : evalOp (Op.ref .int [] "k_tiles") { o13 with mem := mCur } =
              some (Tile.scalar (Int.ofNat nK)) := by
            simp [evalOp_ref, o13, o12, o11, o10, o9, o8, o7, o6, o5, o4, o3, o2, o1, o0,
              BlockState.setReg, hnK_r]
          simp only [evalOp_constInt_l, evalOp_constNat, hKT, Tile.scalar]
          exact hInnerM mCur (by
            simpa [o13, o12, o11, o10, o9, o8, o7, o6, o5, o4, o3, o2, o1, o0, BlockState.setReg]
              using hAgCur)
        -- o15: c_ptrs
        let vCP : Tile .ptr [BM, BN] :=
          ⟨fun ⟨im, ⟨jn, _⟩⟩ => (c_ptr,
            scm * (if pm * BM + im.val < M then pm * BM + im.val else 0) +
            scn * (if pn * BN + jn.val < N then pn * BN + jn.val else 0))⟩
        let o15 := oInner.setReg "c_ptrs" .ptr [BM, BN] vCP
        have ⟨hO15, hO15'⟩ := stepStmt_assign_pair "c_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr)
              (Op.add NumericDType.int Broadcast.nil.consL.consR
                (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat scm).castNatToInt
                  (Op.expandDim 1 (Op.ref .int [BM] "offs_am")))
                (Op.mul NumericDType.int Broadcast.scalarL (Op.constNat scn).castNatToInt
                  (Op.expandDim 0 (Op.ref .int [BN] "offs_bn")))).castIntToNat)) oInner mCur vCP (by
          have hOAMl : evalOp (Op.ref .int [BM] "offs_am") oInner = some vOAM := by
            simp [evalOp_ref, hOAM_l]
          have hOBNl : evalOp (Op.ref .int [BN] "offs_bn") oInner = some vOBN := by
            simp [evalOp_ref, hOBN_l]
          have hscmc : evalOp (Op.constNat scm).castNatToInt oInner = some (Tile.scalar (Int.ofNat scm)) := by
            simp
          have hscnc : evalOp (Op.constNat scn).castNatToInt oInner = some (Tile.scalar (Int.ofNat scn)) := by
            simp
          simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_castIntToNat_l, evalOp_add_l,
            evalOp_mul_l, evalOp_expandDim_1, evalOp_expandDim_0, hOAMl, hOBNl, hscmc, hscnc,
            Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp only [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vOAM, vOBN, vCP,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]
          congr 1; simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Nat.zero_add]) (by simp [Op.SafeAt])
        -- o16: c_mask
        let vCM : Tile .bool [BM, BN] :=
          ⟨fun ⟨im, ⟨jn, _⟩⟩ => decide (pm * BM + im.val < M) && decide (pn * BN + jn.val < N)⟩
        let o16 := o15.setReg "c_mask" .bool [BM, BN] vCM
        have ⟨hO16, hO16'⟩ := stepStmt_assign_pair "c_mask" ((Op.boolAnd Broadcast.nil.consL.consR
              (Op.lt ComparableDType.int Broadcast.scalarR
                (Op.expandDim 1 (Op.ref .int [BM] "offs_cm")) (Op.constNat M).castNatToInt)
              (Op.lt ComparableDType.int Broadcast.scalarR
                (Op.expandDim 0 (Op.ref .int [BN] "offs_cn")) (Op.constNat N).castNatToInt))) o15 mCur vCM (by
          have hOCM15 : evalOp (Op.ref .int [BM] "offs_cm") o15 = some vOCM := by
            simp [evalOp_ref, o15, BlockState.setReg, hOCM_l]
          have hOCN15 : evalOp (Op.ref .int [BN] "offs_cn") o15 = some vOCN := by
            simp [evalOp_ref, o15, BlockState.setReg, hOCN_l]
          have hMc : evalOp (Op.constNat M).castNatToInt o15 = some (Tile.scalar (Int.ofNat M)) := by
            simp
          have hNc : evalOp (Op.constNat N).castNatToInt o15 = some (Tile.scalar (Int.ofNat N)) := by
            simp
          simp only [evalOp_boolAnd_l, evalOp_lt_l, evalOp_expandDim_1, evalOp_expandDim_0,
            hOCM15, hOCN15, hMc, hNc, Option.bind_some]
          apply congrArg some; apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
          simp only [Tile.bop, Tile.cop, ComparableDType.lt, Tile.scalar, vOCM, vOCN, vCM,
            Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast, Nat.cast_lt])
          (by simp [Op.SafeAt])
        -- o17: c
        have hEvalC : ∃ vC, evalOp (Op.castFloat .real dt
            (Op.withPrecision .real IndexComputePrecision.fp32 (Op.ref .real [BM, BN] "accumulator")))
            o16 = some vC := by
          have hAcc16 : evalOp (Op.ref .real [BM, BN] "accumulator") o16 = some vAccF := by
            simp [evalOp_ref, o16, o15, BlockState.setReg, hAcc_l]
          rw [evalOp_castFloat, evalOp_withPrecision_real, hAcc16]; exact ⟨_, rfl⟩
        obtain ⟨vC, hvC⟩ := hEvalC
        let o17 := o16.setReg "c" dt.toTileDType [BM, BN] vC
        have ⟨hO17, hO17'⟩ := stepStmt_assign_pair "c" ((Op.castFloat .real dt
              (Op.withPrecision .real IndexComputePrecision.fp32 (Op.ref .real [BM, BN] "accumulator")))) o16 mCur vC hvC
          (by rw [safeAt_castFloat, safeAt_withPrecision]; simp [Op.SafeAt])
        -- o18: store
        obtain ⟨stx', stxM', hStore, hStore', hW, hWM, hRegs1, hPids1, hNP1, hU1,
            hRegs2, hPids2, hNP2, hU2, hTileEq⟩ :=
          stepStmt_store_ptr_mask_structural (dt := dt.toTileDType)
            (Op.ref .ptr [BM, BN] "c_ptrs") (Op.ref dt.toTileDType [BM, BN] "c")
            (Op.ref .bool [BM, BN] "c_mask")
            (ownTile c_ptr M N scm scn BM BN GM numSMs sp ord) o17 mCur vCP vC vCM
            (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
            (by simp [evalOp_ref, o17, o16, o15, BlockState.setReg])
            (by simp [evalOp_ref, o17, BlockState.setReg])
            (by simp [evalOp_ref, o17, o16, BlockState.setReg])
            (by
              intro ⟨im, ⟨jn, u⟩⟩ hact; cases u
              simp only [vCM, Bool.and_eq_true, decide_eq_true_eq] at hact
              refine ⟨rfl, im, jn, hact.1, hact.2, ?_⟩
              simp only [vCP, hact.1, hact.2, ite_true]
              rw [Nat.mul_comm scm, Nat.mul_comm scn])
            (by
              intro r o ⟨hr, im, jn, hm, hn, ho⟩
              refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, ?_, ?_⟩
              · simp [vCM, pm, pn, tid, agm, nM, nN, hm, hn]
              · simp only [vCP, pm, pn, tid, agm, nM, nN, hm, hn, ite_true]
                exact Prod.ext hr.symm (by rw [ho, Nat.mul_comm scm, Nat.mul_comm scn]))
        have hO17Mem : o17.mem = stx.mem := by
          simp only [o17, o16, o15, hInnerMem, o13, o12, o11, o10, o9, o8, o7, o6, o5, o4, o3, o2,
            o1, o0, BlockState.setReg]
        have hOI' : OuterInv (ord + 1) stx' := by
          rcases hOI_l with ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩
          dsimp only [OuterInv]; rw [hRegs1]
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
            simp [o17, o16, o15, BlockState.setReg, a1, a2, a3, a4, a5, a6, a7, a8]
        refine ⟨stx', stxM', ?_, ?_, ?_, ?_, hRegs2.trans hRegs1.symm, hPids2.trans hPids1.symm,
          hNP2.trans hNP1.symm, hU2.trans hU1.symm, hOI', hTileEq⟩
        · rw [stepStmts.cons_some hO1, stepStmts.cons_some hO2, stepStmts.cons_some hO3,
              stepStmts.cons_some hO4, stepStmts.cons_some hO5, stepStmts.cons_some hO6,
              stepStmts.cons_some hO7, stepStmts.cons_some hO8, stepStmts.cons_some hO9,
              stepStmts.cons_some hO10, stepStmts.cons_some hO11, stepStmts.cons_some hO12,
              stepStmts.cons_some hO13, stepStmts.cons_some hInnerStmt,
              stepStmts.cons_some hO15, stepStmts.cons_some hO16]
          erw [stepStmts.cons_some hO17, stepStmts.cons_some hStore]
          exact stepStmts.nil
        · have hO0m : ({ stx with mem := mCur }.setReg "tile_ordinal" .int [] (Tile.scalar (Int.ofNat ord))) =
              { o0 with mem := mCur } := rfl
          rw [hO0m, stepStmts.cons_some hO1', stepStmts.cons_some hO2', stepStmts.cons_some hO3',
              stepStmts.cons_some hO4', stepStmts.cons_some hO5', stepStmts.cons_some hO6',
              stepStmts.cons_some hO7', stepStmts.cons_some hO8', stepStmts.cons_some hO9',
              stepStmts.cons_some hO10', stepStmts.cons_some hO11', stepStmts.cons_some hO12',
              stepStmts.cons_some hO13', stepStmts.cons_some hInnerStmt',
              stepStmts.cons_some hO15', stepStmts.cons_some hO16']
          erw [stepStmts.cons_some hO17', stepStmts.cons_some hStore']
          exact stepStmts.nil
        · intro r o hnot
          have h1 := hW r o hnot
          rw [hO17Mem] at h1; exact h1
        · intro r o hnot
          have h1 := hWM r o hnot
          exact h1
      obtain ⟨F, F', hOuter, hOuter', hW, hTileEqAll⟩ :=
        stepForRangeIntAux_persistent "tile_ordinal" outerBody
          (own c_ptr M N scm scn BM BN GM numSMs gridSMs idx)
          (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM numSMs gridSMs idx)
          (ownTile c_ptr M N scm scn BM BN GM numSMs sp) OuterInv tps
          (fun ord hord a ha => ⟨ord, hord, ha⟩)
          (fun ord _ a h1 h2 => by
            rcases h1 with ⟨hc, _⟩
            rcases h2 with ⟨_, _, (⟨ha, _⟩ | ⟨hb, _⟩)⟩
            · exact hCA (hc.symm.trans ha)
            · exact hCB (hc.symm.trans hb))
          hOuterStep 0 s20 m (Nat.zero_le _) hOuterInv0
          (by
            simpa [s20, s19, s18, s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4,
              s3, s2, s1, BlockState.setReg] using hAgree)
          (fun _ h => absurd h (Nat.not_lt_zero _))
      have hOuterStmt : stepStmt (Stmt.forRangeInt "tile_ordinal" (Op.constInt (Int.ofNat 0))
          (Op.ref .int [] "tiles_per_SM") (Op.constNat 1) outerBody) s20 = some F := by
        rw [stepStmt]
        have hTPS : evalOp (Op.ref .int [] "tiles_per_SM") s20 = some (Tile.scalar (Int.ofNat tps)) := by
          simp [evalOp_ref, s20, s19, s18, s17, s16, s15, BlockState.setReg]
        simp only [evalOp_constInt_l, evalOp_constNat, hTPS, Tile.scalar]
        exact hOuter
      have hOuterStmt' : stepStmt (Stmt.forRangeInt "tile_ordinal" (Op.constInt (Int.ofNat 0))
          (Op.ref .int [] "tiles_per_SM") (Op.constNat 1) outerBody) { s20 with mem := m } = some F' := by
        rw [stepStmt]
        have hTPS : evalOp (Op.ref .int [] "tiles_per_SM") { s20 with mem := m } =
            some (Tile.scalar (Int.ofNat tps)) := by
          simp [evalOp_ref, s20, s19, s18, s17, s16, s15, BlockState.setReg]
        simp only [evalOp_constInt_l, evalOp_constNat, hTPS, Tile.scalar]
        exact hOuter'
      refine ⟨F, F', ?_, ?_, ?_, ?_⟩
      · rw [stepStmts.cons_some hS1, stepStmts.cons_some hS2, stepStmts.cons_some hS3,
            stepStmts.cons_some hS4, stepStmts.cons_some hS5, stepStmts.cons_some hS6,
            stepStmts.cons_some hS7, stepStmts.cons_some hS8, stepStmts.cons_some hS9,
            stepStmts.cons_some hS10, stepStmts.cons_some hS11, stepStmts.cons_some hS12,
            stepStmts.cons_some hS13, stepStmts.cons_some hS14, stepStmts.cons_some hS15,
            stepStmts.cons_some hS16, stepStmts.cons_some hS17, stepStmts.cons_some hS18,
            stepStmts.cons_some hS19, stepStmts.cons_some hS20, stepStmts.cons_some hOuterStmt]
        exact stepStmts.nil
      · rw [stepStmts.cons_some hS1', stepStmts.cons_some hS2', stepStmts.cons_some hS3',
            stepStmts.cons_some hS4', stepStmts.cons_some hS5', stepStmts.cons_some hS6',
            stepStmts.cons_some hS7', stepStmts.cons_some hS8', stepStmts.cons_some hS9',
            stepStmts.cons_some hS10', stepStmts.cons_some hS11', stepStmts.cons_some hS12',
            stepStmts.cons_some hS13', stepStmts.cons_some hS14', stepStmts.cons_some hS15',
            stepStmts.cons_some hS16', stepStmts.cons_some hS17', stepStmts.cons_some hS18',
            stepStmts.cons_some hS19', stepStmts.cons_some hS20', stepStmts.cons_some hOuterStmt']
        exact stepStmts.nil
      · intro r o hnot
        have h1 := hW r o hnot
        have h2 : s20.mem r o = st0.mem r o := by
          simp only [s20, s19, s18, s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5,
            s4, s3, s2, s1, BlockState.setReg]
        exact h2.symm.trans h1
      · intro r o ⟨ord, hord, hot⟩
        exact hTileEqAll ord hord r o hot
    obtain ⟨F, _, hEx, _, hW, _⟩ := hRun st0.mem (fun _ _ _ => rfl)
    refine ⟨F, hEx, hW, ?_⟩
    intro m hAgree
    obtain ⟨F₁, F', hEx₁, hEx', _, hEq⟩ := hRun m hAgree
    have hF : F₁ = F := Option.some.inj (hEx₁.symm.trans hEx)
    exact ⟨F', hEx', fun r o hown => (hEq r o hown).trans (by rw [hF])⟩
  · intro idx₁ idx₂ hne ⟨r, o⟩
      ⟨to₁, hto₁, _, im₁, jn₁, hm₁, hn₁, ho₁⟩ ⟨to₂, hto₂, _, im₂, jn₂, hm₂, hn₂, ho₂⟩
    dsimp only at hm₁ hn₁ ho₁ hm₂ hn₂ ho₂
    have hsp1 : idx₁.toPids 0 < numSMs := Nat.lt_of_lt_of_le (grid1_pid0_lt idx₁) hGrid
    have hsp2 : idx₂.toPids 0 < numSMs := Nat.lt_of_lt_of_le (grid1_pid0_lt idx₂) hGrid
    have htid1 : idx₁.toPids 0 + to₁ * numSMs < cdiv M BM * cdiv N BN :=
      persistent_tid_lt hSM hsp1 hto₁
    have htid2 : idx₂.toPids 0 + to₂ * numSMs < cdiv M BM * cdiv N BN :=
      persistent_tid_lt hSM hsp2 hto₂
    have hrc := hLayout _ _ _ _ hm₁ hn₁ hm₂ hn₂ (ho₁.symm.trans ho₂)
    have hpm := (block_coord_inj im₁.isLt im₂.isLt hrc.1).1
    have hpn := (block_coord_inj jn₁.isLt jn₂.isLt hrc.2).1
    have htidEq := swizzle1_inj hNN hagmPos htid1 htid2 hpm hpn
    have hspEq : idx₁.toPids 0 = idx₂.toPids 0 := by
      have h1 : (idx₁.toPids 0 + to₁ * numSMs) % numSMs = idx₁.toPids 0 := by
        rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hsp1]
      have h2 : (idx₂.toPids 0 + to₂ * numSMs) % numSMs = idx₂.toPids 0 := by
        rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hsp2]
      rw [← h1, htidEq, h2]
    exact hne (grid1_ext hspEq)

/-- In-bounds write footprint for `matmul_persistent_triton`: every active write across all
SM tile ordinals targets `c_ptr` strictly below `stride2DExtent M N scm scn`. -/
theorem matmul_persistent_triton_foot_inBounds (c_ptr : RegionName)
    (M N scm scn BM BN GM numSMs gridSMs : Nat)
    (hStrides : Valid2DStrides M N scm scn) :
    ∀ idx r o, own c_ptr M N scm scn BM BN GM numSMs gridSMs idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N scm scn := by
  intro idx r o ⟨_, _, hr, _, _, hm, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho]; exact hStrides.offset_lt hm hn⟩

/-- Full structural opaque-FP contract for `matmul_persistent_triton` directly on
`MatmulPersistentTritonScalarCast.TypedSource.originalKernel.toAlgKernel` (both `.fp16` and `.f8e4`
storage variants, for any launch grid `gridSMs ≤ numSMs`). -/

theorem matmul_persistent_triton_structural (storage : Storage)
    (a_ptr b_ptr c_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn BM BN BK GM numSMs gridSMs : Nat)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK)
    (hGM : 0 < GM) (hSM : 0 < numSMs) (hGrid : gridSMs ≤ numSMs)
    (hCA : c_ptr ≠ a_ptr) (hCB : c_ptr ≠ b_ptr)
    (hStrides : Valid2DStrides M N scm scn) (s : BlockState) :
    GridStructural
      (originalKernel storage a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
        BM BN BK GM numSMs).toAlgKernel
      ⟨[gridSMs]⟩
      (own c_ptr M N scm scn BM BN GM numSMs gridSMs)
      (readDom a_ptr b_ptr M N K sam sak sbk sbn BM BN GM numSMs gridSMs) s ∧
    (∀ idx r o, own c_ptr M N scm scn BM BN GM numSMs gridSMs idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N scm scn) := by
  refine ⟨?_, matmul_persistent_triton_foot_inBounds c_ptr M N scm scn BM BN GM numSMs gridSMs hStrides⟩
  have hLayout : Layout2DInjective M N scm scn := hStrides.toLayout
  cases storage
  · have hEq : (originalKernel .fp16 a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
        BM BN BK GM numSMs).toAlgKernel =
        loweredKernel .fp16 a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn BM BN BK GM numSMs := by
      simp [originalKernel, loweredKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
      repeat (first | constructor | rfl)
    rw [hEq]
    exact loweredKernel_structural .fp16 a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
      BM BN BK GM numSMs gridSMs hM hN hBM hBN hBK hGM hSM hGrid hCA hCB hLayout s
  · have hEq : (originalKernel .f8e4 a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
        BM BN BK GM numSMs).toAlgKernel =
        loweredKernel .f8e4 a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn BM BN BK GM numSMs := by
      simp [originalKernel, loweredKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
        ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
        ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
      repeat (first | constructor | rfl)
    rw [hEq]
    exact loweredKernel_structural .f8e4 a_ptr b_ptr c_ptr M N K sam sak sbk sbn scm scn
      BM BN BK GM numSMs gridSMs hM hN hBM hBN hBK hGM hSM hGrid hCA hCB hLayout s

end Row5MatmulPersistentTriton

/-! ## Section 11: Concrete Zero-Binder Non-Vacuity Witnesses (All 10 Rows) -/

/-- Baseline concrete `BlockState` for zero-binder non-vacuity witnesses. -/
private def witnessState0 : BlockState :=
  { mem := fun _ _ => MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun _ _ => 0 }

/-- Zero grid index on a 1D grid `⟨[n]⟩` with `0 < n`. -/
private def zeroIdx1 {n : Nat} (hn : 0 < n) : GridIndex ⟨[n]⟩
  | ⟨0, _⟩ => ⟨0, hn⟩
  | ⟨_ + 1, hk⟩ => absurd hk (by simp [Grid.rank])

private theorem zeroIdx1_pid0 {n : Nat} (hn : 0 < n) : (zeroIdx1 hn).toPids 0 = 0 := by
  simp [GridIndex.toPids, zeroIdx1, Grid.rank]

/-- Zero grid index on a 2D grid `⟨[n₀, n₁]⟩` with `0 < n₀` and `0 < n₁`. -/
private def zeroIdx2 {n₀ n₁ : Nat} (h0 : 0 < n₀) (h1 : 0 < n₁) : GridIndex ⟨[n₀, n₁]⟩
  | ⟨0, _⟩ => ⟨0, h0⟩
  | ⟨1, _⟩ => ⟨0, h1⟩
  | ⟨_ + 2, hk⟩ => absurd hk (by simp [Grid.rank])

private theorem zeroIdx2_pid0 {n₀ n₁ : Nat} (h0 : 0 < n₀) (h1 : 0 < n₁) :
    (zeroIdx2 h0 h1).toPids 0 = 0 := by
  simp [GridIndex.toPids, zeroIdx2, Grid.rank]

private theorem zeroIdx2_pid1 {n₀ n₁ : Nat} (h0 : 0 < n₀) (h1 : 0 < n₁) :
    (zeroIdx2 h0 h1).toPids 1 = 0 := by
  simp [GridIndex.toPids, zeroIdx2, Grid.rank]

/-- Point-mutated memory perturbing a single `(r, o)` cell to test exterior read locality. -/
private def witnessMutateCell (r : RegionName) (o : Nat)
    (m : RegionName → Nat → MemCell) : RegionName → Nat → MemCell :=
  fun r' o' => if r' = r ∧ o' = o then MemCell.real 42 else m r' o'

/-- Concrete runtime scalar state for `triton_matmul` (`4×4×2`, row-major). -/
private def witnessStateTritonMatmul : BlockState :=
  ((((((((witnessState0.setReg "M" .int [] (Tile.scalar (Int.ofNat 4))).setReg
    "N" .int [] (Tile.scalar (Int.ofNat 4))).setReg
    "K" .int [] (Tile.scalar (Int.ofNat 2))).setReg
    "stride_am" .int [] (Tile.scalar (Int.ofNat 2))).setReg
    "stride_ak" .int [] (Tile.scalar (Int.ofNat 1))).setReg
    "stride_bk" .int [] (Tile.scalar (Int.ofNat 4))).setReg
    "stride_bn" .int [] (Tile.scalar (Int.ofNat 1))).setReg
    "stride_cm" .int [] (Tile.scalar (Int.ofNat 4))).setReg
    "stride_cn" .int [] (Tile.scalar (Int.ofNat 1))

/-- Zero-binder non-vacuity witness for Row 1 (`triton_matmul`): launch existence, exterior
write-frame preservation on `("Other", 0)`, and cross-tile `read_locality` on `("C", 0)` under
mutation of another tile's input cell `("A", 4)`. -/
theorem witness_triton_matmul :
    let k := (VeriTile.Bench.TritonBenchG.TritonMatmul.Repair.Source.rawKernel
      .fp16 "A" "B" "C" 2 2 2 2).toAlgKernel
    let g : Grid := ⟨[cdiv 4 2 * cdiv 4 2]⟩
    let s := witnessStateTritonMatmul
    let mAlt := witnessMutateCell "A" 4 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    (∀ idx r o, Row1TritonMatmul.own "C" 4 4 4 1 2 2 2 idx (r, o) → r = "C" ∧ o < 16) := by
  have hArgs : Row1TritonMatmul.RuntimeArgs witnessStateTritonMatmul 4 4 2 2 1 4 1 4 1 := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      simp [witnessStateTritonMatmul, BlockState.setReg]
  obtain ⟨hG, hIB⟩ := Row1TritonMatmul.triton_matmul_structural .fp16 "A" "B" "C"
    4 4 2 2 1 4 1 4 1 2 2 2 2
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (Valid2DStrides.rowMajor 4 4) witnessStateTritonMatmul hArgs
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ h => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[cdiv 4 2 * cdiv 4 2]⟩ := zeroIdx1 (by unfold cdiv; omega)
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with ⟨_, im, k, hk, ho⟩ | ⟨hAB, _⟩
        · simp [idx0, zeroIdx1_pid0, swizzleM1, cdiv] at ho
          have him := im.isLt; split_ifs at ho <;> omega
        · exact absurd hAB (by decide)
      · rfl
    · refine ⟨rfl, ⟨0, by omega⟩, ⟨0, by omega⟩, ?_, ?_, ?_⟩ <;>
        simp [idx0, zeroIdx1_pid0, swizzleM1, swizzleN, cdiv]

/-- Concrete parameters for Row 2 (`matmul_triton1`, `4×4×2`, `2×2×2` tiles). -/
private def witnessParamsTriton1 : VeriTile.Bench.Repairs.MatmulTriton1.Revision001.Core.Parameters :=
  { input := "A", weight := "B", output := "C"
    rows := 4, columns := 4, innerSize := 2
    inputRow := 2, inputInner := 1, weightInner := 4, weightColumn := 1
    outputRow := 4, outputColumn := 1
    blockRows := 2, blockColumns := 2, blockInner := 2, groupRows := 2 }

/-- Zero-binder non-vacuity witness for Row 2 (`matmul_triton1`). -/
theorem witness_matmul_triton1 :
    let p := witnessParamsTriton1
    let k := (VeriTile.Bench.Repairs.MatmulTriton1.Kernel.source p).toAlgKernel
    let g : Grid := ⟨[cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns]⟩
    let s := witnessState0
    let mAlt := witnessMutateCell "A" 4 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    (∀ idx r o, Row2MatmulTriton1.own witnessParamsTriton1 idx (r, o) → r = "C" ∧ o < 16) := by
  have hV : Row2MatmulTriton1.ValidU64 witnessParamsTriton1 := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      (dsimp [witnessParamsTriton1, cdiv]; omega)
  obtain ⟨hG, hIB⟩ := Row2MatmulTriton1.matmul_triton1_structural witnessParamsTriton1 hV
    (Valid2DStrides.rowMajor 4 4) witnessState0
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ h => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[cdiv witnessParamsTriton1.rows witnessParamsTriton1.blockRows *
      cdiv witnessParamsTriton1.columns witnessParamsTriton1.blockColumns]⟩ :=
      zeroIdx1 (by dsimp [witnessParamsTriton1, cdiv]; omega)
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with ⟨_, im, k, _, hk, ho⟩ | ⟨hAB, _⟩
        · simp [idx0, zeroIdx1_pid0, witnessParamsTriton1, cdiv] at ho hk
          have him : im.val < 2 := im.isLt; omega
        · exact absurd hAB (by decide)
      · rfl
    · refine ⟨rfl, ⟨0, by dsimp [witnessParamsTriton1]; omega⟩, ⟨0, by dsimp [witnessParamsTriton1]; omega⟩, ?_, ?_, ?_⟩ <;>
        simp [idx0, zeroIdx1_pid0, witnessParamsTriton1, cdiv]

/-- Concrete parameters for Row 3 (`matmul_triton2`, `4×4×2`, `2×2×2` tiles, `GROUP_M = 2`). -/
private def witnessParamsTriton2 : VeriTile.Bench.Repairs.MatmulTriton2.Revision001.Core.Parameters :=
  { input := "A", weight := "B", output := "C"
    rows := 4, columns := 4, innerSize := 2
    inputRow := 2, inputInner := 1, weightInner := 4, weightColumn := 1
    outputRow := 4, outputColumn := 1
    blockRows := 2, blockColumns := 2, blockInner := 2, groupRows := 2 }

/-- Zero-binder non-vacuity witness for Row 3 (`matmul_triton2`). -/
theorem witness_matmul_triton2 :
    let p := witnessParamsTriton2
    let k := (VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.source p).toAlgKernel
    let g : Grid := ⟨[cdiv p.rows p.blockRows * cdiv p.columns p.blockColumns]⟩
    let s := witnessState0
    let mAlt := witnessMutateCell "A" 4 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    (∀ idx r o, Row3MatmulTriton2.own witnessParamsTriton2 idx (r, o) → r = "C" ∧ o < 16) := by
  have hV : Row3MatmulTriton2.ValidU64 witnessParamsTriton2 := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      (dsimp [witnessParamsTriton2, cdiv]; omega)
  obtain ⟨hG, hIB⟩ := Row3MatmulTriton2.matmul_triton2_structural witnessParamsTriton2 hV
    (Valid2DStrides.rowMajor 4 4) witnessState0
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ h => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[cdiv witnessParamsTriton2.rows witnessParamsTriton2.blockRows *
      cdiv witnessParamsTriton2.columns witnessParamsTriton2.blockColumns]⟩ :=
      zeroIdx1 (by dsimp [witnessParamsTriton2, cdiv]; omega)
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with ⟨_, im, k, _, hk, ho⟩ | ⟨hAB, _⟩
        · simp [idx0, zeroIdx1_pid0, witnessParamsTriton2, swizzleM1, cdiv] at ho hk
          have him : im.val < 2 := im.isLt; omega
        · exact absurd hAB (by decide)
      · rfl
    · refine ⟨rfl, ⟨0, by dsimp [witnessParamsTriton2]; omega⟩, ⟨0, by dsimp [witnessParamsTriton2]; omega⟩, ?_, ?_, ?_⟩ <;>
        simp [idx0, zeroIdx1_pid0, witnessParamsTriton2, swizzleM1, swizzleN, cdiv]

/-- Zero-binder non-vacuity witness for Row 4 (`matmul_triton_autotune`, `ACTIVATION = "leaky_relu"`). -/
theorem witness_matmul_triton_autotune :
    let k := (VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Pasted.originalKernel
      .fp16 "A" "B" "C" 4 4 2 2 1 4 1 4 1 2 2 2 2 "leaky_relu").toAlgKernel
    let g : Grid := ⟨[cdiv 4 2 * cdiv 4 2]⟩
    let s := witnessState0
    let mAlt := witnessMutateCell "A" 4 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    (∀ idx r o, Row4MatmulTritonAutotune.own "C" 4 4 4 1 2 2 2 idx (r, o) → r = "C" ∧ o < 16) := by
  obtain ⟨hG, hIB⟩ := Row4MatmulTritonAutotune.matmul_triton_autotune_structural .fp16 "A" "B" "C"
    4 4 2 2 1 4 1 4 1 2 2 2 2 "leaky_relu"
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (Valid2DStrides.rowMajor 4 4) witnessState0
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ h => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[cdiv 4 2 * cdiv 4 2]⟩ := zeroIdx1 (by unfold cdiv; omega)
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with ⟨_, im, k, hk, ho⟩ | ⟨hAB, _⟩
        · simp [idx0, zeroIdx1_pid0, swizzleM2, cdiv] at ho
          have him := im.isLt; omega
        · exact absurd hAB (by decide)
      · rfl
    · refine ⟨rfl, ⟨0, by omega⟩, ⟨0, by omega⟩, ?_, ?_, ?_⟩ <;>
        simp [idx0, zeroIdx1_pid0, swizzleM2, swizzleN, cdiv]

/-- Zero-binder non-vacuity witness for Row 5 (`matmul_persistent_triton`, 2 SMs × 2 tiles each):
SM 0 processes tiles 0 (`(0,0)`) and 2 (`(0,1)`), both in rows `0..1`, so mutating `("A", 4)`
(row 2, col 0, owned by SM 1's tiles) leaves SM 0's output `("C", 0)` identical. -/
theorem witness_matmul_persistent_triton :
    let k := (VeriTile.Bench.Repairs.MatmulPersistentTritonScalarCast.TypedSource.originalKernel
      .fp16 "A" "B" "C" 4 4 2 2 1 4 1 4 1 2 2 2 2 2).toAlgKernel
    let g : Grid := ⟨[2]⟩
    let s := witnessState0
    let mAlt := witnessMutateCell "A" 4 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    (∀ idx r o, Row5MatmulPersistentTriton.own "C" 4 4 4 1 2 2 2 2 2 idx (r, o) → r = "C" ∧ o < 16) := by
  obtain ⟨hG, hIB⟩ := Row5MatmulPersistentTriton.matmul_persistent_triton_structural .fp16 "A" "B" "C"
    4 4 2 2 1 4 1 4 1 2 2 2 2 2 2
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (by decide) (by decide) (Valid2DStrides.rowMajor 4 4) witnessState0
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ ⟨_, _, h⟩ => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[2]⟩ := zeroIdx1 (by omega)
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with ⟨ord, hord, (⟨_, im, k, hk, ho⟩ | ⟨hAB, _⟩)⟩
        · simp [idx0, zeroIdx1_pid0, Row5MatmulPersistentTriton.tilesPerSM, cdiv] at hord
          have hordCases : ord = 0 ∨ ord = 1 := by omega
          rcases hordCases with rfl | rfl <;>
            (simp [idx0, zeroIdx1_pid0, swizzleM1, cdiv] at ho; have him := im.isLt; split_ifs at ho <;> omega)
        · exact absurd hAB (by decide)
      · rfl
    · refine ⟨0, by simp [idx0, zeroIdx1_pid0, Row5MatmulPersistentTriton.tilesPerSM, cdiv],
        rfl, ⟨0, by omega⟩, ⟨0, by omega⟩, ?_, ?_, ?_⟩ <;>
        simp [idx0, zeroIdx1_pid0, swizzleM1, swizzleN, cdiv]

/-- Concrete parameters for Row 6 (`matmul_tma`, `2×2×2`, `2×2×2` TMA block). -/
private def witnessParamsTma : VeriTile.Bench.TritonBenchG.MatmulTma.FPValue.Parameters :=
  { a := "A", b := "B", c := "C"
    rows := 2, columns := 2, inner := 2
    aRow := 2, aInner := 1, bInner := 2, bColumn := 1, cRow := 2, cColumn := 1
    blockRows := 2, blockColumns := 2, blockInner := 2 }

/-- Zero-binder non-vacuity witness for Row 6 (`matmul_tma`): launch existence, exterior
write-frame preservation on `("Other", 0)`, and `read_locality` under out-of-window mutation
`("A", 4)`. -/
theorem witness_matmul_tma :
    let p := witnessParamsTma
    let k := (VeriTile.Bench.TritonBenchG.MatmulTma.FPValue.source p Bool.false).toAlgKernel
    let g : Grid := ⟨[1, 1]⟩
    let s := witnessState0
    let mAlt := witnessMutateCell "A" 4 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    (∀ idx r o, Row6MatmulTma.own witnessParamsTma idx (r, o) → r = "C" ∧ o < 4) := by
  obtain ⟨hG, hIB⟩ := Row6MatmulTma.matmul_tma_structural witnessParamsTma Bool.false
    (Valid2DStrides.rowMajor 2 2) (by decide) (by decide) witnessState0
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ h => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[1, 1]⟩ := zeroIdx2 (by omega) (by omega)
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with ⟨_, im, ik, ho⟩ | ⟨hAB, _⟩
        · simp only [witnessParamsTma] at ho
          have him := im.isLt; have hik := ik.isLt; omega
        · exact absurd hAB (by decide)
      · rfl
    · refine ⟨rfl, ⟨0, by dsimp [witnessParamsTma]; omega⟩, ⟨0, by dsimp [witnessParamsTma]; omega⟩, ?_⟩
      simp [witnessParamsTma]

/-- Zero-binder non-vacuity witness for Row 7 (`matmul_leakyrelu`, `ACTIVATION = "leaky_relu"`). -/
theorem witness_matmul_leakyrelu :
    let k := (VeriTile.Bench.TritonBenchG.MatmulLeakyrelu.Pasted.originalKernel
      .fp16 "A" "B" "C" 4 4 2 2 1 4 1 4 1 2 2 2 2 "leaky_relu").toAlgKernel
    let g : Grid := ⟨[cdiv 4 2 * cdiv 4 2]⟩
    let s := witnessState0
    let mAlt := witnessMutateCell "A" 4 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    (∀ idx r o, Row7MatmulLeakyrelu.own "C" 4 4 4 1 2 2 2 idx (r, o) → r = "C" ∧ o < 16) := by
  obtain ⟨hG, hIB⟩ := Row7MatmulLeakyrelu.matmul_leakyrelu_structural .fp16 "A" "B" "C"
    4 4 2 2 1 4 1 4 1 2 2 2 2 "leaky_relu"
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (Valid2DStrides.rowMajor 4 4) witnessState0
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ h => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[cdiv 4 2 * cdiv 4 2]⟩ := zeroIdx1 (by unfold cdiv; omega)
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with ⟨_, im, k, hk, ho⟩ | ⟨hAB, _⟩
        · simp [idx0, zeroIdx1_pid0, swizzleM2, cdiv] at ho
          have him := im.isLt; omega
        · exact absurd hAB (by decide)
      · rfl
    · refine ⟨rfl, ⟨0, by omega⟩, ⟨0, by omega⟩, ?_, ?_, ?_⟩ <;>
        simp [idx0, zeroIdx1_pid0, swizzleM2, swizzleN, cdiv]

/-- Zero-binder non-vacuity witness for Row 8 (`matmul_leakyrelu_fp8`, `ACTIVATION = "leaky_relu"`). -/
theorem witness_matmul_leakyrelu_fp8 :
    let k := (VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.Pasted.originalKernel
      "A" "B" "C" 4 4 2 2 1 4 1 4 1 2 2 2 2 "leaky_relu").toAlgKernel
    let g : Grid := ⟨[cdiv 4 2 * cdiv 4 2]⟩
    let s := witnessState0
    let mAlt := witnessMutateCell "A" 4 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    (∀ idx r o, Row8MatmulLeakyreluFp8.own "C" 4 4 4 1 2 2 2 idx (r, o) → r = "C" ∧ o < 16) := by
  obtain ⟨hG, hIB⟩ := Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_structural "A" "B" "C"
    4 4 2 2 1 4 1 4 1 2 2 2 2 "leaky_relu"
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    (Valid2DStrides.rowMajor 4 4) witnessState0
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ h => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[cdiv 4 2 * cdiv 4 2]⟩ := zeroIdx1 (by unfold cdiv; omega)
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with ⟨_, im, k, hk, ho⟩ | ⟨hAB, _⟩
        · simp [idx0, zeroIdx1_pid0, swizzleM2, cdiv] at ho
          have him := im.isLt; omega
        · exact absurd hAB (by decide)
      · rfl
    · refine ⟨rfl, ⟨0, by omega⟩, ⟨0, by omega⟩, ?_, ?_, ?_⟩ <;>
        simp [idx0, zeroIdx1_pid0, swizzleM2, swizzleN, cdiv]

/-- Zero-binder non-vacuity witness for Row 9 (`int4_matmul`, `SPLIT_K = 1`, `BK = 8`, `gs = 4`). -/
theorem witness_int4_matmul :
    let k := (VeriTile.Bench.Repairs.Int4Matmul.KernelSource.sourceKernel
      "A" "B" "C" "BS" "BZP" 4 4 8 8 1 4 1 4 1 4 1 1 1 4 2 2 8 2 1).toAlgKernel
    let g : Grid := ⟨[cdiv 4 2 * cdiv 4 2, 1]⟩
    let s := witnessState0
    let mAlt := witnessMutateCell "A" 16 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "C" 0 = F₁.mem "C" 0) ∧
    (∀ idx r o, Row9Int4Matmul.own "C" 4 4 4 1 2 2 2 idx (r, o) → r = "C" ∧ o < 16) := by
  obtain ⟨hG, hIB⟩ := Row9Int4Matmul.int4_matmul_structural "A" "B" "C" "BS" "BZP"
    4 4 8 8 1 4 1 4 1 4 1 1 1 4 2 2 8 2
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) ⟨1, rfl⟩
    (Valid2DStrides.rowMajor 4 4) witnessState0
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ h => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[cdiv 4 2 * cdiv 4 2, 1]⟩ := zeroIdx2 (by unfold cdiv; omega) (by omega)
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with (⟨_, im, kc, hkc, ho⟩ | ⟨hAB, _⟩) | (⟨hABS, _⟩ | ⟨hABZP, _⟩)
        · simp [idx0, zeroIdx2_pid0, swizzleM1, cdiv] at ho
          have him := im.isLt; omega
        · exact absurd hAB (by decide)
        · exact absurd hABS (by decide)
        · exact absurd hABZP (by decide)
      · rfl
    · refine ⟨rfl, ⟨0, by omega⟩, ⟨0, by omega⟩, ?_, ?_, ?_⟩ <;>
        simp [idx0, zeroIdx2_pid0, swizzleM1, swizzleN, cdiv]

/-- Zero-binder non-vacuity witness for Row 10 (`dequantize_matmul`, `4×4` weight, `2×2` blocks). -/
theorem witness_dequantize_matmul :
    let k := (VeriTile.Bench.Repairs.DequantizeMatmul.TypedSource.dequantizeKernel
      "IntB" "Scale" "FPB" 4 4 4 1 1 4 1 2 2).toAlgKernel
    let g : Grid := ⟨[cdiv 4 2, cdiv 4 2]⟩
    let s := witnessState0
    let mAlt := witnessMutateCell "IntB" 8 s.mem
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k g s F → F.mem "Other" 0 = s.mem "Other" 0) ∧
    (∀ F₁ F₂, Kernel.GridLaunchedOrdinary k g s F₁ →
      Kernel.GridLaunchedOrdinary k g { s with mem := mAlt } F₂ →
      F₂.mem "FPB" 0 = F₁.mem "FPB" 0) ∧
    (∀ idx r o, Row10DequantizeMatmul.own "FPB" 4 4 4 1 2 2 idx (r, o) → r = "FPB" ∧ o < 16) := by
  obtain ⟨hG, hIB⟩ := Row10DequantizeMatmul.dequantize_matmul_structural "IntB" "Scale" "FPB"
    4 4 4 1 1 4 1 2 2 (Valid2DStrides.rowMajor 4 4) witnessState0
  refine ⟨hG.launch_exists, ?_, ?_, hIB⟩
  · intro F hL
    exact hG.frame F hL "Other" 0 (fun _ h => absurd h.1 (by decide))
  · intro F₁ F₂ hL₁ hL₂
    let idx0 : GridIndex ⟨[cdiv 4 2, cdiv 4 2]⟩ := zeroIdx2 (by unfold cdiv; omega) (by unfold cdiv; omega)
    have hpid0 : idx0.toPids 0 = 0 := zeroIdx2_pid0 _ _
    have hpid1 : idx0.toPids 1 = 0 := zeroIdx2_pid1 _ _
    apply hG.read_locality _ F₁ F₂ hL₁ hL₂ idx0
    · intro r o hrd
      unfold witnessMutateCell
      split
      · rename_i hEq
        rcases hEq with ⟨rfl, rfl⟩
        rcases hrd with ⟨_, ik, jn, _, _, ho⟩ | ⟨hBS, _⟩
        · simp only [hpid0, hpid1] at ho
          have hik := ik.isLt; have hjn := jn.isLt; omega
        · exact absurd hBS (by decide)
      · rfl
    · refine ⟨rfl, ⟨0, by omega⟩, ⟨0, by omega⟩, ?_, ?_, ?_⟩ <;> simp [hpid0, hpid1]

/-! ## Section 12: Axiom and Trust-Assumption Audits -/

#axiomsClean GridStructural.ofProgram
#axiomsClean Valid2DStrides.rowMajor
#axiomsClean Valid2DStrides.colMajor
#axiomsClean Valid2DStrides.injective
#axiomsClean Valid2DStrides.offset_lt
#axiomsClean Row1TritonMatmul.triton_matmul_toAlgorithm_ok
#axiomsClean Row1TritonMatmul.triton_matmul_foot_inBounds
#axiomsClean Row1TritonMatmul.triton_matmul_structural
#axiomsClean Row2MatmulTriton1.matmul_triton1_toAlgorithm_ok
#axiomsClean Row2MatmulTriton1.matmul_triton1_foot_inBounds
#axiomsClean Row2MatmulTriton1.matmul_triton1_structural
#axiomsClean Row3MatmulTriton2.matmul_triton2_toAlgorithm_ok
#axiomsClean Row3MatmulTriton2.matmul_triton2_foot_inBounds
#axiomsClean Row3MatmulTriton2.matmul_triton2_structural
#axiomsClean Row4MatmulTritonAutotune.matmul_triton_autotune_toAlgorithm_ok
#axiomsClean Row4MatmulTritonAutotune.matmul_triton_autotune_foot_inBounds
#axiomsClean Row4MatmulTritonAutotune.matmul_triton_autotune_structural
#axiomsClean Row5MatmulPersistentTriton.matmul_persistent_triton_toAlgorithm_ok
#axiomsClean Row5MatmulPersistentTriton.matmul_persistent_triton_foot_inBounds
#axiomsClean Row5MatmulPersistentTriton.matmul_persistent_triton_structural
#axiomsClean Row6MatmulTma.matmul_tma_toAlgorithm_ok
#axiomsClean Row6MatmulTma.matmul_tma_foot_inBounds
#axiomsClean Row6MatmulTma.matmul_tma_structural
#axiomsClean Row7MatmulLeakyrelu.matmul_leakyrelu_toAlgorithm_ok
#axiomsClean Row7MatmulLeakyrelu.matmul_leakyrelu_foot_inBounds
#axiomsClean Row7MatmulLeakyrelu.matmul_leakyrelu_structural
#axiomsClean Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_toAlgorithm_ok
#axiomsClean Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_foot_inBounds
#axiomsClean Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_structural
#axiomsClean Row9Int4Matmul.int4_matmul_toAlgorithm_ok
#axiomsClean Row9Int4Matmul.int4_matmul_foot_inBounds
#axiomsClean Row9Int4Matmul.int4_matmul_structural
#axiomsClean Row10DequantizeMatmul.dequantize_matmul_toAlgorithm_ok
#axiomsClean Row10DequantizeMatmul.dequantize_matmul_foot_inBounds
#axiomsClean Row10DequantizeMatmul.dequantize_matmul_structural
#axiomsClean witness_triton_matmul
#axiomsClean witness_matmul_triton1
#axiomsClean witness_matmul_triton2
#axiomsClean witness_matmul_triton_autotune
#axiomsClean witness_matmul_persistent_triton
#axiomsClean witness_matmul_tma
#axiomsClean witness_matmul_leakyrelu
#axiomsClean witness_matmul_leakyrelu_fp8
#axiomsClean witness_int4_matmul
#axiomsClean witness_dequantize_matmul

/--
info: Trust assumptions used by GridStructural.ofProgram:
  none
-/
#guard_msgs in
#print_trust_assumptions GridStructural.ofProgram

/--
info: Trust assumptions used by Valid2DStrides.rowMajor:
  none
-/
#guard_msgs in
#print_trust_assumptions Valid2DStrides.rowMajor

/--
info: Trust assumptions used by Valid2DStrides.colMajor:
  none
-/
#guard_msgs in
#print_trust_assumptions Valid2DStrides.colMajor

/--
info: Trust assumptions used by Valid2DStrides.injective:
  none
-/
#guard_msgs in
#print_trust_assumptions Valid2DStrides.injective

/--
info: Trust assumptions used by Valid2DStrides.offset_lt:
  none
-/
#guard_msgs in
#print_trust_assumptions Valid2DStrides.offset_lt

/--
info: Trust assumptions used by Row1TritonMatmul.triton_matmul_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row1TritonMatmul.triton_matmul_toAlgorithm_ok

/--
info: Trust assumptions used by Row1TritonMatmul.triton_matmul_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row1TritonMatmul.triton_matmul_foot_inBounds

/--
info: Trust assumptions used by Row1TritonMatmul.triton_matmul_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row1TritonMatmul.triton_matmul_structural

/--
info: Trust assumptions used by Row2MatmulTriton1.matmul_triton1_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row2MatmulTriton1.matmul_triton1_toAlgorithm_ok

/--
info: Trust assumptions used by Row2MatmulTriton1.matmul_triton1_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row2MatmulTriton1.matmul_triton1_foot_inBounds

/--
info: Trust assumptions used by Row2MatmulTriton1.matmul_triton1_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row2MatmulTriton1.matmul_triton1_structural

/--
info: Trust assumptions used by Row3MatmulTriton2.matmul_triton2_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row3MatmulTriton2.matmul_triton2_toAlgorithm_ok

/--
info: Trust assumptions used by Row3MatmulTriton2.matmul_triton2_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row3MatmulTriton2.matmul_triton2_foot_inBounds

/--
info: Trust assumptions used by Row3MatmulTriton2.matmul_triton2_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row3MatmulTriton2.matmul_triton2_structural

/--
info: Trust assumptions used by Row4MatmulTritonAutotune.matmul_triton_autotune_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row4MatmulTritonAutotune.matmul_triton_autotune_toAlgorithm_ok

/--
info: Trust assumptions used by Row4MatmulTritonAutotune.matmul_triton_autotune_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row4MatmulTritonAutotune.matmul_triton_autotune_foot_inBounds

/--
info: Trust assumptions used by Row4MatmulTritonAutotune.matmul_triton_autotune_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row4MatmulTritonAutotune.matmul_triton_autotune_structural

/--
info: Trust assumptions used by Row5MatmulPersistentTriton.matmul_persistent_triton_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row5MatmulPersistentTriton.matmul_persistent_triton_toAlgorithm_ok

/--
info: Trust assumptions used by Row5MatmulPersistentTriton.matmul_persistent_triton_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row5MatmulPersistentTriton.matmul_persistent_triton_foot_inBounds

/--
info: Trust assumptions used by Row5MatmulPersistentTriton.matmul_persistent_triton_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row5MatmulPersistentTriton.matmul_persistent_triton_structural

/--
info: Trust assumptions used by Row6MatmulTma.matmul_tma_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row6MatmulTma.matmul_tma_toAlgorithm_ok

/--
info: Trust assumptions used by Row6MatmulTma.matmul_tma_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row6MatmulTma.matmul_tma_foot_inBounds

/--
info: Trust assumptions used by Row6MatmulTma.matmul_tma_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row6MatmulTma.matmul_tma_structural

/--
info: Trust assumptions used by Row7MatmulLeakyrelu.matmul_leakyrelu_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row7MatmulLeakyrelu.matmul_leakyrelu_toAlgorithm_ok

/--
info: Trust assumptions used by Row7MatmulLeakyrelu.matmul_leakyrelu_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row7MatmulLeakyrelu.matmul_leakyrelu_foot_inBounds

/--
info: Trust assumptions used by Row7MatmulLeakyrelu.matmul_leakyrelu_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row7MatmulLeakyrelu.matmul_leakyrelu_structural

/--
info: Trust assumptions used by Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_toAlgorithm_ok

/--
info: Trust assumptions used by Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_foot_inBounds

/--
info: Trust assumptions used by Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row8MatmulLeakyreluFp8.matmul_leakyrelu_fp8_structural

/--
info: Trust assumptions used by Row9Int4Matmul.int4_matmul_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row9Int4Matmul.int4_matmul_toAlgorithm_ok

/--
info: Trust assumptions used by Row9Int4Matmul.int4_matmul_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row9Int4Matmul.int4_matmul_foot_inBounds

/--
info: Trust assumptions used by Row9Int4Matmul.int4_matmul_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row9Int4Matmul.int4_matmul_structural

/--
info: Trust assumptions used by Row10DequantizeMatmul.dequantize_matmul_toAlgorithm_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions Row10DequantizeMatmul.dequantize_matmul_toAlgorithm_ok

/--
info: Trust assumptions used by Row10DequantizeMatmul.dequantize_matmul_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row10DequantizeMatmul.dequantize_matmul_foot_inBounds

/--
info: Trust assumptions used by Row10DequantizeMatmul.dequantize_matmul_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row10DequantizeMatmul.dequantize_matmul_structural

/--
info: Trust assumptions used by witness_triton_matmul:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_triton_matmul

/--
info: Trust assumptions used by witness_matmul_triton1:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matmul_triton1

/--
info: Trust assumptions used by witness_matmul_triton2:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matmul_triton2

/--
info: Trust assumptions used by witness_matmul_triton_autotune:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matmul_triton_autotune

/--
info: Trust assumptions used by witness_matmul_persistent_triton:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matmul_persistent_triton

/--
info: Trust assumptions used by witness_matmul_tma:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matmul_tma

/--
info: Trust assumptions used by witness_matmul_leakyrelu:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matmul_leakyrelu

/--
info: Trust assumptions used by witness_matmul_leakyrelu_fp8:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matmul_leakyrelu_fp8

/--
info: Trust assumptions used by witness_int4_matmul:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_int4_matmul

/--
info: Trust assumptions used by witness_dequantize_matmul:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_dequantize_matmul


/-! ## Section 11: atomic split-K accumulation as a commutative per-program update -/

namespace AtomicSplitK

/-- Real payload of a memory cell as read by a `.real` atomic add (non-real cells read as `0`). -/
def readReal (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some v => v.unbotD 0
  | none => 0

/-- Cell after one `.real` atomic add of contribution `w` (the `stepStmt` read-add-write). -/
def atomicCell (c : MemCell) (w : WithBot ℝ) : MemCell :=
  MemCell.of .real (some ((WithBot.realAdd (some (readReal c)) w).unbotD 0))

open Classical in
/-- Memory after applying contribution `w o` atomically to every cell `(r, o)` of footprint `P`. -/
noncomputable def atomicUpdate (P : WriteFootprint) (w : Nat → WithBot ℝ)
    (m : RegionName → Nat → MemCell) : RegionName → Nat → MemCell :=
  fun r o => if P (r, o) then atomicCell (m r o) (w o) else m r o

theorem readReal_of_real (x : ℝ) : readReal (MemCell.of .real (some x)) = x := by
  simp [readReal]

/-- Two finite atomic contributions to one cell commute. -/
theorem atomicCell_comm (c : MemCell) {a b : WithBot ℝ} (ha : a ≠ ⊥) (hb : b ≠ ⊥) :
    atomicCell (atomicCell c a) b = atomicCell (atomicCell c b) a := by
  obtain ⟨a', rfl⟩ := WithBot.ne_bot_iff_exists.mp ha
  obtain ⟨b', rfl⟩ := WithBot.ne_bot_iff_exists.mp hb
  simp only [atomicCell, readReal_of_real]
  congr 2
  simp [WithBot.realAdd, Option.map₂]
  ring

/-- Atomic updates with finite contributions commute, whatever their footprints. -/
theorem atomicUpdate_comm (P Q : WriteFootprint) {v w : Nat → WithBot ℝ}
    (hv : ∀ o, v o ≠ ⊥) (hw : ∀ o, w o ≠ ⊥) (m : RegionName → Nat → MemCell) :
    atomicUpdate P v (atomicUpdate Q w m) = atomicUpdate Q w (atomicUpdate P v m) := by
  classical
  funext r o
  unfold atomicUpdate
  by_cases hP : P (r, o) <;> by_cases hQ : Q (r, o) <;> simp [hP, hQ]
  exact atomicCell_comm _ (hw o) (hv o)

/-- The `stepStmt` atomic-add write at one cell, as a memory function. -/
theorem writeMemTyped_atomic_mem (s : BlockState) (r : RegionName) (o : Nat) (w : WithBot ℝ) :
    (s.writeMemTyped .real r o (NumericDType.real.add (s.readMemValue .real r o) w)).mem =
      fun r' o' => if r' = r ∧ o' = o then atomicCell (s.mem r o) w else s.mem r' o' := by
  funext r' o'
  simp only [BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.readMemValue,
    BlockState.readMemAs, atomicCell, readReal, NumericDType.add]
  split_ifs with h
  · obtain ⟨rfl, rfl⟩ := h
    generalize s.mem r' o' = c
    obtain ⟨dt, val⟩ := c
    cases dt <;> rfl
  · rfl

/-- Masked atomic-add fold with pairwise distinct active addresses: every hit cell receives
exactly one atomic contribution and every other cell is unchanged. -/
theorem foldl_atomicAdd_real_unique {sh : TileShape}
    (pv : Tile .ptr sh) (vv : Tile .real sh) (mv : Tile .bool sh) (w : Nat → WithBot ℝ) :
    ∀ (l : List (TileIndex sh)) (s : BlockState), l.Nodup →
      (∀ i ∈ l, ∀ j ∈ l, mv.data i = Bool.true → mv.data j = Bool.true → pv.data i = pv.data j → i = j) →
      (∀ i ∈ l, mv.data i = Bool.true → vv.data i = w (pv.data i).2) →
      ∀ r o, (l.foldl (fun acc i =>
          if mv.data i then
            acc.writeMemTyped .real (pv.data i).1 (pv.data i).2
              (NumericDType.real.add (acc.readMemValue .real (pv.data i).1 (pv.data i).2) (vv.data i))
          else acc) s).mem r o =
        if ∃ i ∈ l, mv.data i = Bool.true ∧ pv.data i = (r, o) then atomicCell (s.mem r o) (w o)
        else s.mem r o
  | [], s, _, _, _, r, o => by simp
  | hd :: tl, s, hnd, hinj, hval, r, o => by
      classical
      rw [List.foldl_cons]
      have hnd' := (List.nodup_cons.mp hnd)
      have ih := foldl_atomicAdd_real_unique pv vv mv w tl
      by_cases hact : mv.data hd = Bool.true
      · simp only [hact, if_true]
        set s' := s.writeMemTyped .real (pv.data hd).1 (pv.data hd).2
          (NumericDType.real.add (s.readMemValue .real (pv.data hd).1 (pv.data hd).2) (vv.data hd))
        have hs' : s'.mem = fun r' o' => if r' = (pv.data hd).1 ∧ o' = (pv.data hd).2 then
            atomicCell (s.mem (pv.data hd).1 (pv.data hd).2) (vv.data hd) else s.mem r' o' :=
          writeMemTyped_atomic_mem s _ _ _
        rw [ih s' hnd'.2 (fun i hi j hj => hinj i (List.mem_cons_of_mem _ hi) j
            (List.mem_cons_of_mem _ hj))
          (fun i hi => hval i (List.mem_cons_of_mem _ hi)) r o, hs']
        by_cases hhd : pv.data hd = (r, o)
        · have hnot : ¬ ∃ i ∈ tl, mv.data i = Bool.true ∧ pv.data i = (r, o) := by
            rintro ⟨i, hi, hai, hpi⟩
            have := hinj i (List.mem_cons_of_mem _ hi) hd List.mem_cons_self hai hact
              (hpi.trans hhd.symm)
            exact hnd'.1 (this ▸ hi)
          have hex : ∃ i ∈ hd :: tl, mv.data i = Bool.true ∧ pv.data i = (r, o) :=
            ⟨hd, List.mem_cons_self, hact, hhd⟩
          rw [if_neg hnot, if_pos hex, hhd]
          simp only [and_self, if_true]
          rw [hval hd List.mem_cons_self hact, hhd]
        · have hne : ¬ ((r = (pv.data hd).1) ∧ (o = (pv.data hd).2)) := by
            rintro ⟨h1, h2⟩; exact hhd (Prod.ext h1.symm h2.symm)
          have hiff : (∃ i ∈ hd :: tl, mv.data i = Bool.true ∧ pv.data i = (r, o)) ↔
              (∃ i ∈ tl, mv.data i = Bool.true ∧ pv.data i = (r, o)) := by
            constructor
            · rintro ⟨i, hi, hai, hpi⟩
              rcases List.mem_cons.mp hi with rfl | hi'
              · exact absurd hpi hhd
              · exact ⟨i, hi', hai, hpi⟩
            · rintro ⟨i, hi, hai, hpi⟩; exact ⟨i, List.mem_cons_of_mem _ hi, hai, hpi⟩
          simp only [hne, if_false, hiff]
      · have hfalse : mv.data hd = Bool.false := by simpa using hact
        simp only [hfalse, Bool.false_eq_true, ↓reduceIte]
        rw [ih s hnd'.2 (fun i hi j hj => hinj i (List.mem_cons_of_mem _ hi) j
            (List.mem_cons_of_mem _ hj))
          (fun i hi => hval i (List.mem_cons_of_mem _ hi)) r o]
        have hiff : (∃ i ∈ hd :: tl, mv.data i = Bool.true ∧ pv.data i = (r, o)) ↔
            (∃ i ∈ tl, mv.data i = Bool.true ∧ pv.data i = (r, o)) := by
          constructor
          · rintro ⟨i, hi, hai, hpi⟩
            rcases List.mem_cons.mp hi with rfl | hi'
            · simp [hfalse] at hai
            · exact ⟨i, hi', hai, hpi⟩
          · rintro ⟨i, hi, hai, hpi⟩; exact ⟨i, List.mem_cons_of_mem _ hi, hai, hpi⟩
        simp only [hiff]


/-! ### Finiteness of real tiles (atomic contributions are finite, so they commute) -/

/-- Every lane of a real tile is finite (not `⊥`). -/
def FiniteTile {sh : TileShape} (t : Tile .real sh) : Prop := ∀ i, t.data i ≠ ⊥

theorem readMemValue_real_ne_bot (s : BlockState) (r : RegionName) (o : Nat) :
    s.readMemValue .real r o ≠ ⊥ := by
  simp only [BlockState.readMemValue, BlockState.readMemAs]
  split <;> exact WithBot.coe_ne_bot

theorem realAdd_ne_bot {x y : WithBot ℝ} (hx : x ≠ ⊥) (hy : y ≠ ⊥) :
    WithBot.realAdd x y ≠ ⊥ := by
  obtain ⟨x', rfl⟩ := WithBot.ne_bot_iff_exists.mp hx
  obtain ⟨y', rfl⟩ := WithBot.ne_bot_iff_exists.mp hy
  exact WithBot.coe_ne_bot

theorem realMul_ne_bot {x y : WithBot ℝ} (hx : x ≠ ⊥) (hy : y ≠ ⊥) :
    WithBot.realMul x y ≠ ⊥ := by
  obtain ⟨x', rfl⟩ := WithBot.ne_bot_iff_exists.mp hx
  obtain ⟨y', rfl⟩ := WithBot.ne_bot_iff_exists.mp hy
  exact WithBot.coe_ne_bot

theorem dot_finite {M K N : Nat} {va : Tile .real [M, K]} {vb : Tile .real [K, N]}
    (ha : FiniteTile va) (hb : FiniteTile vb) : FiniteTile (Tile.dot [] va vb) := by
  intro ⟨m, n, u⟩
  cases u
  show (@Finset.sum (Fin K) (WithBot ℝ) _ Finset.univ fun k => Option.map₂ (· * ·)
    (va.data (m, k, PUnit.unit)) (vb.data (k, n, PUnit.unit))) ≠ ⊥
  refine Finset.sum_induction _ (fun x : WithBot ℝ => x ≠ ⊥) (fun a b ha hb => ?_)
    WithBot.coe_ne_bot (fun k _ => realMul_ne_bot (ha _) (hb _))
  obtain ⟨a', rfl⟩ := WithBot.ne_bot_iff_exists.mp ha
  obtain ⟨b', rfl⟩ := WithBot.ne_bot_iff_exists.mp hb
  exact WithBot.coe_ne_bot

theorem load_real_maskOther_finite {sh : TileShape}
    (ptr : Op .ptr sh) (mk : Op .bool sh) (other : Op .real sh) (pad : PaddingOption)
    (s : BlockState) (pv : Tile .ptr sh) (mv : Tile .bool sh) (ov : Tile .real sh) (v : Tile .real sh)
    (hp : evalOp ptr s = some pv) (hm : evalOp mk s = some mv) (ho : evalOp other s = some ov)
    (hov : FiniteTile ov)
    (h : evalOp (.load .real (.ptr ptr) (.maskOther mk other) pad) s = some v) : FiniteTile v := by
  simp only [evalOp, hp, hm, ho, bind, Option.bind_some, ite_true, Option.some.injEq] at h
  subst h
  intro i
  show (if mv.data i then _ else _) ≠ ⊥
  split
  · exact readMemValue_real_ne_bot _ _ _
  · exact hov i

theorem const_zero_broadcast_finite {sh : TileShape} (s : BlockState) :
    ∃ ov : Tile .real sh, evalOp ((Op.const 0).broadcast sh) s = some ov ∧ FiniteTile ov :=
  ⟨⟨fun _ => ((0 : ℝ) : WithBot ℝ)⟩, by simp [evalOp_broadcast_l]; rfl,
    fun _ => WithBot.coe_ne_bot⟩

end AtomicSplitK

namespace AtomicSplitK

theorem evalOp_add_dot_castReal_finite {M K N : Nat}
    {acc : Op .real [M, N]} {a : Op .real [M, K]} {b : Op .real [K, N]} {s : BlockState}
    {vAcc : Tile .real [M, N]} {va : Tile .real [M, K]} {vb : Tile .real [K, N]}
    (h1 : evalOp acc s = some vAcc) (h2 : evalOp a s = some va) (h3 : evalOp b s = some vb)
    (hAcc : FiniteTile vAcc) (ha : FiniteTile va) (hb : FiniteTile vb) :
    ∃ v, evalOp (Op.add NumericDType.real Broadcast.nil.consSame.consSame acc
      (a.dot (batch := []) (Op.castFloat .real .real b))) s = some v ∧ FiniteTile v := by
  have hb' : evalOp (Op.castFloat .real .real b) s =
      some ⟨fun i => FloatDType.cast .real .real (vb.data i)⟩ := by
    rw [evalOp_castFloat_real_real, h3]; rfl
  have hDot : evalOp (a.dot (batch := []) (Op.castFloat .real .real b)) s =
      some (Tile.dot [] va ⟨fun i => FloatDType.cast .real .real (vb.data i)⟩) := by
    rw [evalOp_dot_2d, h2]; dsimp only [Option.bind]
    erw [hb']; rfl
  rw [evalOp_add_l, h1]; dsimp only [Option.bind]
  erw [hDot]
  exact ⟨_, rfl, fun i => realAdd_ne_bot (hAcc _) (dot_finite ha (fun j => hb j) _)⟩

/-- The `k`-th loop step of split `sp` reads inner index `sp * BK + ik + k * BK * S`, which lies in
K-slice `sp` (its block index is `sp` modulo `S`). -/
theorem slice_mod {BK S sp ik k : Nat} (hBK : 0 < BK) (hik : ik < BK) (hsp : sp < S) :
    ((sp * BK + ik + k * BK * S) / BK) % S = sp := by
  have h : sp * BK + ik + k * BK * S = ik + BK * (sp + k * S) := by ring
  rw [h, Nat.add_mul_div_left _ _ hBK, Nat.div_eq_of_lt hik, Nat.zero_add,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hsp]

end AtomicSplitK

/-! ### Row 9 with `SPLIT_K = S ≥ 2`: the `tl.atomic_add` path of `int4_matmul` -/

namespace Row9Int4MatmulSplitK

open VeriTile.Bench.Repairs.Int4Matmul.KernelSource
open AtomicSplitK

/-- Output tile of program `(pid, sp)` on grid `[cdiv M BM * cdiv N BN, S]`: the masked
`[BM, BN]` tile `(pm, pn)` of `pid`. All `S` split programs of one `pid` share it. -/
def ownS (c_ptr : RegionName) (M N scm scn BM BN GM S : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN, S]⟩) : WriteFootprint :=
  let pm := swizzleM1 (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  let pn := swizzleN (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  fun a =>
    a.1 = c_ptr ∧
    ∃ im : Fin BM, ∃ jn : Fin BN,
      pm * BM + im.val < M ∧ pn * BN + jn.val < N ∧
      a.2 = (pm * BM + im.val) * scm + (pn * BN + jn.val) * scn

/-- Read domain of program `(pid, sp)`: tile `(pm, pn)` of A, B, scales and zeros, restricted to
the inner indices `kc < K` of K-slice `sp` (`(kc / BK) % S = sp`). Distinct splits of one tile read
disjoint K-slices. -/
def readDomS (a_ptr b_ptr bs_ptr bzp_ptr : RegionName)
    (M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S : Nat)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN, S]⟩) : WriteFootprint :=
  let pm := swizzleM1 (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  let pn := swizzleN (cdiv M BM) (cdiv N BN) GM (idx.toPids 0)
  let sp := idx.toPids 1
  fun a =>
    ((a.1 = a_ptr ∧
        ∃ im : Fin BM, ∃ kc : Nat, kc < K ∧ (kc / BK) % S = sp ∧
          a.2 = ((pm * BM + im.val) % M) * sam + kc * sak) ∨
     (a.1 = b_ptr ∧
        ∃ jn : Fin BN, ∃ kc : Nat, kc < K ∧ (kc / BK) % S = sp ∧
          a.2 = (kc / 8) * sbk + ((pn * BN + jn.val) % N) * sbn)) ∨
    ((a.1 = bs_ptr ∧
        ∃ jn : Fin BN, ∃ kc : Nat, kc < K ∧ (kc / BK) % S = sp ∧
          a.2 = (kc / gs) * sbsk + ((pn * BN + jn.val) % N) * sbsn) ∨
     (a.1 = bzp_ptr ∧
        ∃ jn : Fin BN, ∃ kc : Nat, kc < K ∧ (kc / BK) % S = sp ∧
          a.2 = (kc / gs) * sbzpk + (((pn * BN + jn.val) % N) / 8) * sbzpn))

/-- Per-program contract of the quoted `int4_matmul` source kernel for `SPLIT_K = S ≥ 2`.
Program `(pid, sp)` runs to completion and its only effect on memory is one `.real` atomic add of
a finite contribution `w o` to each cell of its masked output tile `ownS idx`. The contribution
depends only on memory inside `readDomS idx` (A, B, scale and zero-point cells of K-slice `sp`);
every cell outside the tile is unchanged. No floating-point value is claimed for `w`. -/
theorem int4_matmul_splitK_program (a_ptr b_ptr c_ptr bs_ptr bzp_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S : Nat)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK)
    (hGM : 0 < GM) (hgs : 0 < gs) (hBK8 : 8 ∣ BK) (hS : 2 ≤ S)
    (hStrides : Valid2DStrides M N scm scn) (st : BlockState)
    (idx : GridIndex ⟨[cdiv M BM * cdiv N BN, S]⟩) :
    ∃ w : Nat → WithBot ℝ, (∀ o, w o ≠ ⊥) ∧
      ∀ m : RegionName → Nat → MemCell,
        (∀ r o, readDomS a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn
          gs BM BN BK GM S idx (r, o) → m r o = st.mem r o) →
        ∃ F, exec (sourceKernel a_ptr b_ptr c_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn scm scn
            sbsk sbsn sbzpk sbzpn gs BM BN BK GM S).toAlgKernel
            { st.withGridIndex idx with mem := m } = some F ∧
          F.mem = atomicUpdate (ownS c_ptr M N scm scn BM BN GM S idx) w m := by
    have hLayout : Layout2DInjective M N scm scn := hStrides.toLayout
    have hNN : 0 < cdiv N BN := cdiv_pos hN hBN
    have hNM : 0 < cdiv M BM := cdiv_pos hM hBM
    obtain ⟨qK, hqK⟩ := hBK8
    have hStepB : (BK * S * sbk) / 8 = qK * S * sbk := by
      rw [hqK, show 8 * qK * S * sbk = 8 * (qK * S * sbk) by ring]
      exact Nat.mul_div_right (qK * S * sbk) (by omega)
    set st0 := st.withGridIndex idx
    set pid := idx.toPids 0
    have hpidLt : pid < cdiv M BM * cdiv N BN := grid2_pid0_lt idx
    set sp := idx.toPids 1
    have hspLt : sp < S := grid2_pid1_lt idx
    have hst0_p0 : st0.pids 0 = pid :=
      BlockState.withGridIndex_pids_in_rank st idx ⟨0, Nat.zero_lt_succ 1⟩
    have hst0_p1 : st0.pids 1 = sp := by
      have h1 := BlockState.withGridIndex_pids_in_rank st idx ⟨1, Nat.lt_succ_self 1⟩
      have h2 : (idx ⟨1, Nat.lt_succ_self 1⟩).val = idx.toPids 1 := by
        simp [GridIndex.toPids]
      exact h1.trans h2
    let nM := cdiv M BM
    let nN := cdiv N BN
    let nK := cdiv K BK
    let nKS := cdiv K (BK * S)
    let npg := GM * nN
    let gid := pid / npg
    let fpm := gid * GM
    let gsm := min (nM - fpm) GM
    let pm := swizzleM1 nM nN GM pid
    let pn := swizzleN nM nN GM pid
    obtain ⟨hnpgPos, hfpmLt, hgsmPos, _⟩ := swizzle_group_bounds hNN hGM hpidLt
    have hfpmLe : fpm ≤ nM := Nat.le_of_lt hfpmLt
    let ck := sourceKernel a_ptr b_ptr c_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn scm scn
      sbsk sbsn sbzpk sbzpn gs BM BN BK GM S
    unfold exec sourceKernel
    simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
    -- 1: pid
    let s1 := st0.setReg "pid" .nat [] (Tile.scalar pid)
    have ⟨hS1, hS1'⟩ := stepStmt_assign_forall "pid" (Op.programId 0) st0 (Tile.scalar pid)
      (by simp [hst0_p0]) (by simp [Op.SafeAt])
    -- 2: pid_sp_k
    let s2 := s1.setReg "pid_sp_k" .nat [] (Tile.scalar sp)
    have ⟨hS2, hS2'⟩ := stepStmt_assign_forall "pid_sp_k" (Op.programId 1) s1 (Tile.scalar sp)
      (by simp [s1, BlockState.setReg, hst0_p1]) (by simp [Op.SafeAt])
    -- 3: num_pid_m
    let s3 := s2.setReg "num_pid_m" .nat [] (Tile.scalar nM)
    have ⟨hS3, hS3'⟩ := stepStmt_assign_forall "num_pid_m" (Op.div NumericDType.nat Broadcast.nil (Op.sub NumericDType.nat Broadcast.nil (Op.add NumericDType.nat Broadcast.nil (Op.constNat M) (Op.constNat BM)) (Op.constNat 1)) (Op.constNat BM)) s2 (Tile.scalar nM) (by
      simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.div, Tile.scalar, nM, cdiv])
      (by simp [Op.SafeAt])
    -- 4: num_pid_n
    let s4 := s3.setReg "num_pid_n" .nat [] (Tile.scalar nN)
    have ⟨hS4, hS4'⟩ := stepStmt_assign_forall "num_pid_n" (Op.div NumericDType.nat Broadcast.nil (Op.sub NumericDType.nat Broadcast.nil (Op.add NumericDType.nat Broadcast.nil (Op.constNat N) (Op.constNat BN)) (Op.constNat 1)) (Op.constNat BN)) s3 (Tile.scalar nN) (by
      simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.div, Tile.scalar, nN, cdiv])
      (by simp [Op.SafeAt])
    -- 5: num_pid_k
    let s5 := s4.setReg "num_pid_k" .nat [] (Tile.scalar nK)
    have ⟨hS5, hS5'⟩ := stepStmt_assign_forall "num_pid_k" (Op.div NumericDType.nat Broadcast.nil (Op.sub NumericDType.nat Broadcast.nil (Op.add NumericDType.nat Broadcast.nil (Op.constNat K) (Op.constNat BK)) (Op.constNat 1)) (Op.constNat BK)) s4 (Tile.scalar nK) (by
      simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.div, Tile.scalar, nK, cdiv])
      (by simp [Op.SafeAt])
    -- 6: num_pid_in_group
    let s6 := s5.setReg "num_pid_in_group" .nat [] (Tile.scalar npg)
    have ⟨hS6, hS6'⟩ := stepStmt_assign_forall "num_pid_in_group" (Op.mul NumericDType.nat Broadcast.nil (Op.constNat GM) (Op.ref TileDType.nat [] "num_pid_n")) s5 (Tile.scalar npg) (by
      simp [-Tile.scalar_eta, s5, s4, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar, npg, nN])
      (by simp [Op.SafeAt])
    -- 7: group_id
    let s7 := s6.setReg "group_id" .nat [] (Tile.scalar gid)
    have ⟨hS7, hS7'⟩ := stepStmt_assign_forall "group_id" (Op.floorDiv IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid") ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_in_group") (Op.constNat 0)).natRequire (Op.ref TileDType.nat [] "num_pid_in_group"))) s6 (Tile.scalar gid) (by
      have hpid6 : evalOp (Op.ref .nat [] "pid") s6 = some (Tile.scalar pid) := by
        simp [evalOp_ref, s6, s5, s4, s3, s2, s1, BlockState.setReg]
      have hnpg6 := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_pid_in_group") s6 npg
        (by simp [evalOp_ref, s6, BlockState.setReg]) hnpgPos
      simp only [evalOp_floorDiv_l, hpid6, hnpg6, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro i; cases i; rfl) (by simp [Op.SafeAt])
    -- 8: first_pid_m
    let s8 := s7.setReg "first_pid_m" .nat [] (Tile.scalar fpm)
    have ⟨hS8, hS8'⟩ := stepStmt_assign_forall "first_pid_m" (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "group_id") (Op.constNat GM)) s7 (Tile.scalar fpm) (by
      simp [-Tile.scalar_eta, s7, BlockState.setReg, Tile.bop, NumericDType.mul, Tile.scalar, fpm, gid])
      (by simp [Op.SafeAt])
    -- 9: group_size_m
    let s9 := s8.setReg "group_size_m" .nat [] (Tile.scalar gsm)
    have ⟨hS9, hS9'⟩ := stepStmt_assign_forall "group_size_m" ((Op.lt ComparableDType.nat Broadcast.nil ((Op.ge ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_m") (Op.ref TileDType.nat [] "first_pid_m")).natRequire (Op.sub NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_m") (Op.ref TileDType.nat [] "first_pid_m"))) (Op.constNat GM)).where ((Op.ge ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_m") (Op.ref TileDType.nat [] "first_pid_m")).natRequire (Op.sub NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_m") (Op.ref TileDType.nat [] "first_pid_m"))) (Op.constNat GM)) s8 (Tile.scalar gsm) (by
      have hSub := evalOp_natRequire_ge (Op.ref .nat [] "num_pid_m") (Op.ref .nat [] "first_pid_m")
        s8 nM fpm
        (by simp [evalOp_ref, s8, s7, s6, s5, s4, s3, BlockState.setReg])
        (by simp [evalOp_ref, s8, BlockState.setReg]) hfpmLe
      simp only [evalOp_where_l, evalOp_lt_l, hSub, evalOp_constNat, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro i; cases i
      simp only [Tile.select, Tile.cop, ComparableDType.lt, Tile.scalar, gsm,
        Broadcast.leftIndex, Broadcast.rightIndex, Nat.min_def]
      by_cases hlt : nM - fpm < GM
      · simp [hlt, Nat.le_of_lt hlt]
      · by_cases heq : nM - fpm = GM
        · simp [heq]
        · simp [hlt, show ¬ (nM - fpm ≤ GM) by omega]) (by simp [Op.SafeAt])
    -- 10: pid_m
    let s10 := s9.setReg "pid_m" .nat [] (Tile.scalar pm)
    have ⟨hS10, hS10'⟩ := stepStmt_assign_forall "pid_m" (Op.add NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "first_pid_m") (Op.mod IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid") ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "group_size_m") (Op.constNat 0)).natRequire (Op.ref TileDType.nat [] "group_size_m")))) s9 (Tile.scalar pm) (by
      have hfpm9 : evalOp (Op.ref .nat [] "first_pid_m") s9 = some (Tile.scalar fpm) := by
        simp [evalOp_ref, s9, s8, BlockState.setReg]
      have hpid9 : evalOp (Op.ref .nat [] "pid") s9 = some (Tile.scalar pid) := by
        simp [evalOp_ref, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg]
      have hgsm9 := evalOp_natRequire_ne_zero (Op.ref .nat [] "group_size_m") s9 gsm
        (by simp [evalOp_ref, s9, BlockState.setReg]) hgsmPos
      simp only [evalOp_add_l, evalOp_mod_l, hfpm9, hpid9, hgsm9, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro i; cases i; rfl) (by simp [Op.SafeAt])
    -- 11: pid_n
    let s11 := s10.setReg "pid_n" .nat [] (Tile.scalar pn)
    have ⟨hS11, hS11'⟩ := stepStmt_assign_forall "pid_n" (Op.floorDiv IntegralDType.nat Broadcast.nil (Op.mod IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid") ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "num_pid_in_group") (Op.constNat 0)).natRequire (Op.ref TileDType.nat [] "num_pid_in_group"))) ((Op.ne ComparableDType.nat Broadcast.nil (Op.ref TileDType.nat [] "group_size_m") (Op.constNat 0)).natRequire (Op.ref TileDType.nat [] "group_size_m"))) s10 (Tile.scalar pn) (by
      have hpid10 : evalOp (Op.ref .nat [] "pid") s10 = some (Tile.scalar pid) := by
        simp [evalOp_ref, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg]
      have hnpg10 := evalOp_natRequire_ne_zero (Op.ref .nat [] "num_pid_in_group") s10 npg
        (by simp [evalOp_ref, s10, s9, s8, s7, s6, BlockState.setReg]) hnpgPos
      have hgsm10 := evalOp_natRequire_ne_zero (Op.ref .nat [] "group_size_m") s10 gsm
        (by simp [evalOp_ref, s10, s9, BlockState.setReg]) hgsmPos
      simp only [evalOp_floorDiv_l, evalOp_mod_l, hpid10, hnpg10, hgsm10, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro i; cases i; rfl) (by simp [Op.SafeAt])
    -- 12: offs_am
    let vOAM : Tile .nat [BM] := ⟨fun ⟨im, _⟩ => (pm * BM + im.val) % M⟩
    let s12 := s11.setReg "offs_am" .nat [BM] vOAM
    have ⟨hS12, hS12'⟩ := stepStmt_assign_forall "offs_am" (Op.mod IntegralDType.nat Broadcast.scalarR (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_m") (Op.constNat BM)) (Op.arange BM)) ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat M) (Op.constNat 0)).natRequire (Op.constNat M))) s11 vOAM (by
      have hpm11 : evalOp (Op.ref .nat [] "pid_m") s11 = some (Tile.scalar pm) := by
        simp [evalOp_ref, s11, s10, BlockState.setReg]
      have hReqM := evalOp_natRequire_ne_zero (Op.constNat M) s11 M (evalOp_constNat _ _) hM
      simp only [evalOp_mod_l, evalOp_add_l, evalOp_mul_l, hpm11, hReqM, evalOp_constNat,
        evalOp_arange, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl) (by simp [Op.SafeAt])
    -- 13: offs_bn
    let vOBN : Tile .nat [BN] := ⟨fun ⟨jn, _⟩ => (pn * BN + jn.val) % N⟩
    let s13 := s12.setReg "offs_bn" .nat [BN] vOBN
    have ⟨hS13, hS13'⟩ := stepStmt_assign_forall "offs_bn" (Op.mod IntegralDType.nat Broadcast.scalarR (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_n") (Op.constNat BN)) (Op.arange BN)) ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat N) (Op.constNat 0)).natRequire (Op.constNat N))) s12 vOBN (by
      have hpn12 : evalOp (Op.ref .nat [] "pid_n") s12 = some (Tile.scalar pn) := by
        simp [evalOp_ref, s12, s11, BlockState.setReg]
      have hReqN := evalOp_natRequire_ne_zero (Op.constNat N) s12 N (evalOp_constNat _ _) hN
      simp only [evalOp_mod_l, evalOp_add_l, evalOp_mul_l, hpn12, hReqN, evalOp_constNat,
        evalOp_arange, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl) (by simp [Op.SafeAt])
    -- 14: offs_k
    let vOK : Tile .nat [BK] := ⟨fun ⟨ik, _⟩ => sp * BK + ik.val⟩
    let s14 := s13.setReg "offs_k" .nat [BK] vOK
    have ⟨hS14, hS14'⟩ := stepStmt_assign_forall "offs_k" (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_sp_k") (Op.constNat BK)) (Op.arange BK)) s13 vOK (by
      have hsp13 : evalOp (Op.ref .nat [] "pid_sp_k") s13 = some (Tile.scalar sp) := by
        simp [evalOp_ref, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, BlockState.setReg]
      simp only [evalOp_add_l, evalOp_mul_l, hsp13, evalOp_constNat, evalOp_arange, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro ⟨ik, u⟩; cases u
      simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vOK,
        Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
    -- 15: a_ptrs
    let mkAP (k : Nat) : Tile .ptr [BM, BK] :=
      ⟨fun ⟨im, ⟨ik, _⟩⟩ => (a_ptr, ((pm * BM + im.val) % M) * sam + (sp * BK + ik.val + k * BK * S) * sak)⟩
    let s15 := s14.setReg "a_ptrs" .ptr [BM, BK] (mkAP 0)
    have ⟨hS15, hS15'⟩ := stepStmt_assign_forall "a_ptrs" (Op.ptrAdd Broadcast.scalarL (Op.ptrBase a_ptr) (Op.add NumericDType.nat Broadcast.nil.consL.consR (Op.mul NumericDType.nat Broadcast.scalarR (Op.expandDim (shape := [BM]) 1 (Op.ref TileDType.nat [BM] "offs_am")) (Op.constNat sam)) (Op.mul NumericDType.nat Broadcast.scalarR (Op.expandDim (shape := [BK]) 0 (Op.ref TileDType.nat [BK] "offs_k")) (Op.constNat sak)))) s14 (mkAP 0) (by
      have hOAM14 : evalOp (Op.ref .nat [BM] "offs_am") s14 = some vOAM := by
        simp [evalOp_ref, s14, s13, s12, BlockState.setReg]
      have hOK14 : evalOp (Op.ref .nat [BK] "offs_k") s14 = some vOK := by
        simp [evalOp_ref, s14, BlockState.setReg]
      simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
        evalOp_expandDim_1, evalOp_expandDim_0, hOAM14, hOK14, evalOp_constNat, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
      simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar, vOAM, vOK, mkAP,
        Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
    -- 16: b_ptrs
    let mkBP (k : Nat) : Tile .ptr [BK, BN] :=
      ⟨fun ⟨ik, ⟨jn, _⟩⟩ => (b_ptr, ((sp * BK + ik.val + k * BK * S) / 8) * sbk + ((pn * BN + jn.val) % N) * sbn)⟩
    let s16 := s15.setReg "b_ptrs" .ptr [BK, BN] (mkBP 0)
    have ⟨hS16, hS16'⟩ := stepStmt_assign_forall "b_ptrs" (Op.ptrAdd Broadcast.scalarL (Op.ptrBase b_ptr) (Op.add NumericDType.nat Broadcast.nil.consL.consR (Op.mul NumericDType.nat Broadcast.scalarR (Op.tritonDiv IntegralDType.nat Broadcast.scalarR (Op.expandDim (shape := [BK]) 1 (Op.ref TileDType.nat [BK] "offs_k")) (Op.constNat 8)) (Op.constNat sbk)) (Op.mul NumericDType.nat Broadcast.scalarR (Op.expandDim (shape := [BN]) 0 (Op.ref TileDType.nat [BN] "offs_bn")) (Op.constNat sbn)))) s15 (mkBP 0) (by
      have hOK15 : evalOp (Op.ref .nat [BK] "offs_k") s15 = some vOK := by
        simp [evalOp_ref, s15, s14, BlockState.setReg]
      have hOBN15 : evalOp (Op.ref .nat [BN] "offs_bn") s15 = some vOBN := by
        simp [evalOp_ref, s15, s14, s13, BlockState.setReg]
      simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
        evalOp_floorDiv_l, evalOp_expandDim_1, evalOp_expandDim_0, hOK15, hOBN15,
        evalOp_constNat, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
      simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, IntegralDType.floorDiv, Tile.scalar,
        vOK, vOBN, mkBP, Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
    -- 17: accumulator
    let vAcc0 : Tile .real [BM, BN] := ⟨fun _ => (0 : ℝ)⟩
    let s17 := s16.setReg "accumulator" .real [BM, BN] vAcc0
    have ⟨hS17, hS17'⟩ := stepStmt_assign_forall "accumulator" (Op.full [BM, BN] (Op.const 0)) s16
      vAcc0 (by simp; rfl) (by simp [Op.SafeAt])
    -- 18: K-loop
    let loopBody : List Stmt :=
      [Stmt.assign .ptr [BK, BN] "bs_ptrs"
         (Op.ptrAdd Broadcast.scalarL (Op.ptrBase bs_ptr)
           (Op.add NumericDType.nat Broadcast.nil.consL.consR
             (Op.mul NumericDType.nat Broadcast.scalarR
               (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                 (Op.add NumericDType.nat Broadcast.scalarR
                   (Op.expandDim 1 (Op.ref .nat [BK] "offs_k"))
                   (Op.mul NumericDType.nat Broadcast.nil
                     (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                     (Op.constNat S)))
                 ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat gs) (Op.constNat 0)).natRequire
                   (Op.constNat gs)))
               (Op.constNat sbsk))
             (Op.mul NumericDType.nat Broadcast.scalarR
               (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat sbsn)))),
       Stmt.assign .ptr [BK, BN] "bzp_ptrs"
         (Op.ptrAdd Broadcast.scalarL (Op.ptrBase bzp_ptr)
           (Op.add NumericDType.nat Broadcast.nil.consL.consR
             (Op.mul NumericDType.nat Broadcast.scalarR
               (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                 (Op.add NumericDType.nat Broadcast.scalarR
                   (Op.expandDim 1 (Op.ref .nat [BK] "offs_k"))
                   (Op.mul NumericDType.nat Broadcast.nil
                     (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                     (Op.constNat S)))
                 ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat gs) (Op.constNat 0)).natRequire
                   (Op.constNat gs)))
               (Op.constNat sbzpk))
             (Op.mul NumericDType.nat Broadcast.scalarR
               (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                 (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat 8))
               (Op.constNat sbzpn)))),
       Stmt.assign .nat [BK, 1] "b_shift_bits"
         (Op.mul NumericDType.nat Broadcast.scalarR
           (Op.tritonMod IntegralDType.nat Broadcast.scalarR
             (Op.expandDim 1 (Op.ref .nat [BK] "offs_k")) (Op.constNat 8))
           (Op.constNat 4)),
       Stmt.assign .nat [1, BN] "bzp_shift_bits"
         (Op.mul NumericDType.nat Broadcast.scalarR
           (Op.tritonMod IntegralDType.nat Broadcast.scalarR
             (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat 8))
           (Op.constNat 4)),
       Stmt.assign .bool [BK] "k_mask"
         (Op.lt ComparableDType.nat Broadcast.scalarR
           (Op.add NumericDType.nat Broadcast.scalarR (Op.ref .nat [BK] "offs_k")
             (Op.mul NumericDType.nat Broadcast.nil
               (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
               (Op.constNat S)))
           (Op.constNat K)),
       Stmt.assign .real [BM, BK] "a"
         (Op.load .real (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
           (MaskOpt.maskOther
             (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
               (Op.expandDim 0 (Op.ref .bool [BK] "k_mask")))
             ((Op.const 0).broadcast [BM, BK]))),
       Stmt.assign .int [BK, BN] "b"
         (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
           (MaskOpt.maskOther
             (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
               (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
             ((Op.constInt 0).broadcast [BK, BN]))),
       Stmt.assign .real [BK, BN] "bs"
         (Op.load .real (MemAccess.ptr (Op.ref .ptr [BK, BN] "bs_ptrs"))
           (MaskOpt.maskOther
             (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
               (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
             ((Op.const 0).broadcast [BK, BN]))),
       Stmt.assign .int [BK, BN] "bzp"
         (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "bzp_ptrs"))
           (MaskOpt.maskOther
             (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
               (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
             ((Op.constInt 0).broadcast [BK, BN]))),
       Stmt.assign .int [BK, BN] "int_b"
         (Op.unsignedToInt 32
           (Op.bitAnd Broadcast.scalarR
             (Op.intToUnsigned 32
               (Op.intShiftRight Broadcast.nil.consR.consSame (Op.ref .int [BK, BN] "b")
                 ((Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [BK, 1] "b_shift_bits")
                   (Op.constNat 32)).natRequire (Op.ref .nat [BK, 1] "b_shift_bits"))))
             (Op.intToUnsigned 32 (Op.constInt 15)))),
       Stmt.assign .int [BK, BN] "int_bzp"
         (Op.unsignedToInt 32
           (Op.bitAnd Broadcast.scalarR
             (Op.intToUnsigned 32
               (Op.intShiftRight Broadcast.nil.consSame.consR (Op.ref .int [BK, BN] "bzp")
                 ((Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [1, BN] "bzp_shift_bits")
                   (Op.constNat 32)).natRequire (Op.ref .nat [1, BN] "bzp_shift_bits"))))
             (Op.intToUnsigned 32 (Op.constInt 15)))),
       Stmt.assign .real [BK, BN] "b"
         (Op.castFloat .real .real
           (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
             (Op.sub NumericDType.int Broadcast.nil.consSame.consSame
               (Op.ref .int [BK, BN] "int_b") (Op.ref .int [BK, BN] "int_bzp")).intToReal
             (Op.ref .real [BK, BN] "bs"))),
       Stmt.assign .real [BM, BN] "accumulator"
         (Op.add NumericDType.real Broadcast.nil.consSame.consSame (Op.ref .real [BM, BN] "accumulator")
           ((Op.ref .real [BM, BK] "a").dot (batch := [])
             (Op.castFloat .real .real (Op.ref .real [BK, BN] "b")))),
       Stmt.assign .ptr [BM, BK] "a_ptrs"
         (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptrs")
           (Op.mul NumericDType.nat Broadcast.nil
             (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S)) (Op.constNat sak))),
       Stmt.assign .ptr [BK, BN] "b_ptrs"
         (Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptrs")
           (Op.tritonDiv IntegralDType.nat Broadcast.nil
             (Op.mul NumericDType.nat Broadcast.nil
               (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S)) (Op.constNat sbk))
             (Op.constNat 8)))]
    let Inv (k : Nat) (stx : BlockState) : Prop :=
      stx.regs .nat [] "pid_m" = some (Tile.scalar pm) ∧
      stx.regs .nat [] "pid_n" = some (Tile.scalar pn) ∧
      stx.regs .nat [BN] "offs_bn" = some vOBN ∧
      stx.regs .nat [BK] "offs_k" = some vOK ∧
      stx.regs .ptr [BM, BK] "a_ptrs" = some (mkAP k) ∧
      stx.regs .ptr [BK, BN] "b_ptrs" = some (mkBP k) ∧
      (∃ vAcc, stx.regs .real [BM, BN] "accumulator" = some vAcc ∧ FiniteTile vAcc)
    have hInv0 : Inv 0 s17 := by
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ⟨vAcc0, ?_, fun _ => WithBot.coe_ne_bot⟩⟩ <;>
        simp [s17, s16, s15, s14, s13, s12, s11, s10, BlockState.setReg]
    have hLoopStep : ∀ (k : Nat) (stx : BlockState), k < nKS → Inv k stx →
        ∃ stx', stepStmts loopBody (stx.setReg "k" .nat [] (Tile.scalar k)) = some stx' ∧
          stx'.mem = stx.mem ∧ Inv (k + 1) stx' ∧
          ∀ m', (∀ r o, readDomS a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S idx (r, o) →
            m' r o = stx.mem r o) →
            stepStmts loopBody ({ stx with mem := m' }.setReg "k" .nat [] (Tile.scalar k)) =
              some { stx' with mem := m' } := by
      intro k stx _ hI
      rcases hI with ⟨hpm_r, hpn_r, hOBN_r, hOK_r, hAP_r, hBP_r, ⟨vAcc, hAcc_r, hAccFin⟩⟩
      let t0 := stx.setReg "k" .nat [] (Tile.scalar k)
      -- b1: bs_ptrs
      let vBSP : Tile .ptr [BK, BN] :=
        ⟨fun ⟨ik, ⟨jn, _⟩⟩ => (bs_ptr, ((sp * BK + ik.val + k * BK * S) / gs) * sbsk + ((pn * BN + jn.val) % N) * sbsn)⟩
      let t1 := t0.setReg "bs_ptrs" .ptr [BK, BN] vBSP
      have hB1 := stepStmt_assign_forall "bs_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase bs_ptr)
           (Op.add NumericDType.nat Broadcast.nil.consL.consR
             (Op.mul NumericDType.nat Broadcast.scalarR
               (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                 (Op.add NumericDType.nat Broadcast.scalarR
                   (Op.expandDim 1 (Op.ref .nat [BK] "offs_k"))
                   (Op.mul NumericDType.nat Broadcast.nil
                     (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                     (Op.constNat S)))
                 ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat gs) (Op.constNat 0)).natRequire
                   (Op.constNat gs)))
               (Op.constNat sbsk))
             (Op.mul NumericDType.nat Broadcast.scalarR
               (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat sbsn))))) t0 vBSP (by
        have hOK0 : evalOp (Op.ref .nat [BK] "offs_k") t0 = some vOK := by
          simp [evalOp_ref, t0, BlockState.setReg, hOK_r]
        have hOBN0 : evalOp (Op.ref .nat [BN] "offs_bn") t0 = some vOBN := by
          simp [evalOp_ref, t0, BlockState.setReg, hOBN_r]
        have hk0 : evalOp (Op.ref .nat [] "k") t0 = some (Tile.scalar k) := by
          simp [evalOp_ref, t0, BlockState.setReg]
        have hReqGs := evalOp_natRequire_ne_zero (Op.constNat gs) t0 gs (evalOp_constNat _ _) hgs
        simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
          evalOp_floorDiv_l, evalOp_expandDim_1, evalOp_expandDim_0, hOK0, hOBN0, hk0, hReqGs,
          evalOp_constNat, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
        simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, IntegralDType.floorDiv, Tile.scalar,
          vOK, vOBN, vBSP, Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
      -- b2: bzp_ptrs
      let vBZP : Tile .ptr [BK, BN] :=
        ⟨fun ⟨ik, ⟨jn, _⟩⟩ => (bzp_ptr, ((sp * BK + ik.val + k * BK * S) / gs) * sbzpk + (((pn * BN + jn.val) % N) / 8) * sbzpn)⟩
      let t2 := t1.setReg "bzp_ptrs" .ptr [BK, BN] vBZP
      have hB2 := stepStmt_assign_forall "bzp_ptrs" ((Op.ptrAdd Broadcast.scalarL (Op.ptrBase bzp_ptr)
           (Op.add NumericDType.nat Broadcast.nil.consL.consR
             (Op.mul NumericDType.nat Broadcast.scalarR
               (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                 (Op.add NumericDType.nat Broadcast.scalarR
                   (Op.expandDim 1 (Op.ref .nat [BK] "offs_k"))
                   (Op.mul NumericDType.nat Broadcast.nil
                     (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
                     (Op.constNat S)))
                 ((Op.ne ComparableDType.nat Broadcast.nil (Op.constNat gs) (Op.constNat 0)).natRequire
                   (Op.constNat gs)))
               (Op.constNat sbzpk))
             (Op.mul NumericDType.nat Broadcast.scalarR
               (Op.tritonDiv IntegralDType.nat Broadcast.scalarR
                 (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat 8))
               (Op.constNat sbzpn))))) t1 vBZP (by
        have hOK1 : evalOp (Op.ref .nat [BK] "offs_k") t1 = some vOK := by
          simp [evalOp_ref, t1, t0, BlockState.setReg, hOK_r]
        have hOBN1 : evalOp (Op.ref .nat [BN] "offs_bn") t1 = some vOBN := by
          simp [evalOp_ref, t1, t0, BlockState.setReg, hOBN_r]
        have hk1 : evalOp (Op.ref .nat [] "k") t1 = some (Tile.scalar k) := by
          simp [evalOp_ref, t1, t0, BlockState.setReg]
        have hReqGs := evalOp_natRequire_ne_zero (Op.constNat gs) t1 gs (evalOp_constNat _ _) hgs
        simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
          evalOp_floorDiv_l, evalOp_expandDim_1, evalOp_expandDim_0, hOK1, hOBN1, hk1, hReqGs,
          evalOp_constNat, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
        simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.mul, IntegralDType.floorDiv, Tile.scalar,
          vOK, vOBN, vBZP, Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
      -- b3: b_shift_bits
      let vBSB : Tile .nat [BK, 1] := ⟨fun ⟨ik, ⟨_, _⟩⟩ => ((sp * BK + ik.val) % 8) * 4⟩
      let t3 := t2.setReg "b_shift_bits" .nat [BK, 1] vBSB
      have hB3 := stepStmt_assign_forall "b_shift_bits" ((Op.mul NumericDType.nat Broadcast.scalarR
           (Op.tritonMod IntegralDType.nat Broadcast.scalarR
             (Op.expandDim 1 (Op.ref .nat [BK] "offs_k")) (Op.constNat 8))
           (Op.constNat 4))) t2 vBSB (by
        have hOK2 : evalOp (Op.ref .nat [BK] "offs_k") t2 = some vOK := by
          simp [evalOp_ref, t2, t1, t0, BlockState.setReg, hOK_r]
        have hExp : evalOp (Op.expandDim (shape := [BK]) 1 (Op.ref .nat [BK] "offs_k")) t2 =
            some (Tile.expandDim 1 vOK) := by
          rw [evalOp_expandDim, hOK2]; rfl
        simp only [Op.tritonMod, evalOp_mul_l, evalOp_mod_l, evalOp_constNat]
        erw [hExp]
        simp only [Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨j0, u⟩⟩; cases u; rfl)
        (by rw [Op.SafeAt]; refine ⟨?_, by rw [Op.SafeAt]; trivial⟩; rw [Op.SafeAt]
            exact ⟨by erw [safeAt_expandDim_gen, Op.SafeAt]; trivial, by rw [Op.SafeAt]; trivial⟩)
      -- b4: bzp_shift_bits
      let vBZPSB : Tile .nat [1, BN] := ⟨fun ⟨_, ⟨jn, _⟩⟩ => (((pn * BN + jn.val) % N) % 8) * 4⟩
      let t4 := t3.setReg "bzp_shift_bits" .nat [1, BN] vBZPSB
      have hB4 := stepStmt_assign_forall "bzp_shift_bits" ((Op.mul NumericDType.nat Broadcast.scalarR
           (Op.tritonMod IntegralDType.nat Broadcast.scalarR
             (Op.expandDim 0 (Op.ref .nat [BN] "offs_bn")) (Op.constNat 8))
           (Op.constNat 4))) t3 vBZPSB (by
        have hOBN3 : evalOp (Op.ref .nat [BN] "offs_bn") t3 = some vOBN := by
          simp [evalOp_ref, t3, t2, t1, t0, BlockState.setReg, hOBN_r]
        simp [Op.tritonMod, evalOp_mod_l, evalOp_expandDim_0, hOBN3, evalOp_constNat]
        apply Tile.ext; intro ⟨i0, ⟨jn, u⟩⟩; cases u; rfl) (by simp [Op.SafeAt])
      -- b5: k_mask
      let vKM : Tile .bool [BK] := ⟨fun ⟨ik, _⟩ => decide (sp * BK + ik.val + k * BK * S < K)⟩
      let t5 := t4.setReg "k_mask" .bool [BK] vKM
      have hB5 := stepStmt_assign_forall "k_mask" ((Op.lt ComparableDType.nat Broadcast.scalarR
           (Op.add NumericDType.nat Broadcast.scalarR (Op.ref .nat [BK] "offs_k")
             (Op.mul NumericDType.nat Broadcast.nil
               (Op.mul NumericDType.nat Broadcast.nil (Op.ref .nat [] "k") (Op.constNat BK))
               (Op.constNat S)))
           (Op.constNat K))) t4 vKM (by
        have hOK4 : evalOp (Op.ref .nat [BK] "offs_k") t4 = some vOK := by
          simp [evalOp_ref, t4, t3, t2, t1, t0, BlockState.setReg, hOK_r]
        have hk4 : evalOp (Op.ref .nat [] "k") t4 = some (Tile.scalar k) := by
          simp [evalOp_ref, t4, t3, t2, t1, t0, BlockState.setReg]
        simp only [evalOp_lt_l, evalOp_add_l, evalOp_mul_l, hOK4, hk4, evalOp_constNat,
          Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, u⟩; cases u
        simp [-Tile.scalar_eta, Tile.cop, Tile.bop, ComparableDType.lt, NumericDType.add, NumericDType.mul,
          Tile.scalar, vOK, vKM, Broadcast.leftIndex, Broadcast.rightIndex]) (by simp [Op.SafeAt])
      -- b6: load a
      have hAP5 : evalOp (Op.ref .ptr [BM, BK] "a_ptrs") t5 = some (mkAP k) := by
        simp [evalOp_ref, t5, t4, t3, t2, t1, t0, BlockState.setReg, hAP_r]
      have hKMA5 : evalOp (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
          (Op.expandDim 0 (Op.ref .bool [BK] "k_mask"))) t5 =
          some ⟨fun ⟨_, ⟨ik, _⟩⟩ => decide (sp * BK + ik.val + k * BK * S < K)⟩ := by
        have hKM5 : evalOp (Op.ref .bool [BK] "k_mask") t5 = some vKM := by
          simp [evalOp_ref, t5, BlockState.setReg]
        simp only [evalOp_remap_l, evalOp_expandDim_0, hKM5, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u; rfl
      obtain ⟨vA, hLoadA, hLoadAM⟩ := evalOp_load_ptr_maskOther_forall (dt := .real)
        (Op.ref .ptr [BM, BK] "a_ptrs")
        (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
          (Op.expandDim 0 (Op.ref .bool [BK] "k_mask")))
        ((Op.const 0).broadcast [BM, BK]) .zero
        (readDomS a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S idx)
        t5 (mkAP k) _ ⟨fun _ => some (0 : ℝ)⟩
        (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
        hAP5 hKMA5 (by simp [evalOp_broadcast_l])
        (by
          intro ⟨im, ⟨ik, u⟩⟩ hact; cases u
          have hlt : sp * BK + ik.val + k * BK * S < K := of_decide_eq_true hact
          exact Or.inl (Or.inl ⟨rfl, im, sp * BK + ik.val + k * BK * S, hlt, slice_mod hBK ik.isLt hspLt, rfl⟩))
      have hAFin : FiniteTile vA := load_real_maskOther_finite _ _ _ _ t5 (mkAP k) _
        ⟨fun _ => some (0 : ℝ)⟩ vA hAP5 hKMA5 (by simp [evalOp_broadcast_l])
        (fun _ => WithBot.coe_ne_bot) hLoadA
      let t6 := t5.setReg "a" .real [BM, BK] vA
      -- b7: load b (.int)
      have hBP6 : evalOp (Op.ref .ptr [BK, BN] "b_ptrs") t6 = some (mkBP k) := by
        simp [evalOp_ref, t6, t5, t4, t3, t2, t1, t0, BlockState.setReg, hBP_r]
      have hKMB6 : evalOp (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
          (Op.expandDim 1 (Op.ref .bool [BK] "k_mask"))) t6 =
          some ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (sp * BK + ik.val + k * BK * S < K)⟩ := by
        have hKM6 : evalOp (Op.ref .bool [BK] "k_mask") t6 = some vKM := by
          simp [evalOp_ref, t6, t5, BlockState.setReg]
        simp only [evalOp_remap_l, evalOp_expandDim_1, hKM6, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
      obtain ⟨vBi, hLoadB, hLoadBM⟩ := evalOp_load_ptr_maskOther_forall (dt := .int)
        (Op.ref .ptr [BK, BN] "b_ptrs")
        (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
          (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
        ((Op.constInt 0).broadcast [BK, BN]) .zero
        (readDomS a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S idx)
        t6 (mkBP k) _ ⟨fun _ => (0 : Int)⟩
        (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
        hBP6 hKMB6 (by simp)
        (by
          intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
          have hlt : sp * BK + ik.val + k * BK * S < K := of_decide_eq_true hact
          exact Or.inl (Or.inr ⟨rfl, jn, sp * BK + ik.val + k * BK * S, hlt, slice_mod hBK ik.isLt hspLt, rfl⟩))
      let t7 := t6.setReg "b" .int [BK, BN] vBi
      -- b8: load bs
      have hBSP7 : evalOp (Op.ref .ptr [BK, BN] "bs_ptrs") t7 = some vBSP := by
        simp [evalOp_ref, t7, t6, t5, t4, t3, t2, t1, BlockState.setReg]
      have hKMB7 : evalOp (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
          (Op.expandDim 1 (Op.ref .bool [BK] "k_mask"))) t7 =
          some ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (sp * BK + ik.val + k * BK * S < K)⟩ := by
        have hKM7 : evalOp (Op.ref .bool [BK] "k_mask") t7 = some vKM := by
          simp [evalOp_ref, t7, t6, t5, BlockState.setReg]
        simp only [evalOp_remap_l, evalOp_expandDim_1, hKM7, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
      obtain ⟨vBs, hLoadBs, hLoadBsM⟩ := evalOp_load_ptr_maskOther_forall (dt := .real)
        (Op.ref .ptr [BK, BN] "bs_ptrs")
        (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
          (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
        ((Op.const 0).broadcast [BK, BN]) .zero
        (readDomS a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S idx)
        t7 vBSP _ ⟨fun _ => some (0 : ℝ)⟩
        (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
        hBSP7 hKMB7 (by simp [evalOp_broadcast_l])
        (by
          intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
          have hlt : sp * BK + ik.val + k * BK * S < K := of_decide_eq_true hact
          exact Or.inr (Or.inl ⟨rfl, jn, sp * BK + ik.val + k * BK * S, hlt, slice_mod hBK ik.isLt hspLt, rfl⟩))
      have hBsFin : FiniteTile vBs := load_real_maskOther_finite _ _ _ _ t7 vBSP _
        ⟨fun _ => some (0 : ℝ)⟩ vBs hBSP7 hKMB7 (by simp [evalOp_broadcast_l])
        (fun _ => WithBot.coe_ne_bot) hLoadBs
      let t8 := t7.setReg "bs" .real [BK, BN] vBs
      -- b9: load bzp
      have hBZP8 : evalOp (Op.ref .ptr [BK, BN] "bzp_ptrs") t8 = some vBZP := by
        simp [evalOp_ref, t8, t7, t6, t5, t4, t3, t2, BlockState.setReg]
      have hKMB8 : evalOp (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
          (Op.expandDim 1 (Op.ref .bool [BK] "k_mask"))) t8 =
          some ⟨fun ⟨ik, ⟨_, _⟩⟩ => decide (sp * BK + ik.val + k * BK * S < K)⟩ := by
        have hKM8 : evalOp (Op.ref .bool [BK] "k_mask") t8 = some vKM := by
          simp [evalOp_ref, t8, t7, t6, t5, BlockState.setReg]
        simp only [evalOp_remap_l, evalOp_expandDim_1, hKM8, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u; rfl
      obtain ⟨vBzp, hLoadBzp, hLoadBzpM⟩ := evalOp_load_ptr_maskOther_forall (dt := .int)
        (Op.ref .ptr [BK, BN] "bzp_ptrs")
        (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
          (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
        ((Op.constInt 0).broadcast [BK, BN]) .zero
        (readDomS a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S idx)
        t8 vBZP _ ⟨fun _ => (0 : Int)⟩
        (by simp [Op.SafeAt]) (by simp [Op.SafeAt]) (by simp [Op.SafeAt])
        hBZP8 hKMB8 (by simp)
        (by
          intro ⟨ik, ⟨jn, u⟩⟩ hact; cases u
          have hlt : sp * BK + ik.val + k * BK * S < K := of_decide_eq_true hact
          exact Or.inr (Or.inr ⟨rfl, jn, sp * BK + ik.val + k * BK * S, hlt, slice_mod hBK ik.isLt hspLt, rfl⟩))
      let t9 := t8.setReg "bzp" .int [BK, BN] vBzp
      -- b10: int_b
      have hReqBSB : evalOp ((Op.lt ComparableDType.nat Broadcast.scalarR
          (Op.ref .nat [BK, 1] "b_shift_bits") (Op.constNat 32)).natRequire
          (Op.ref .nat [BK, 1] "b_shift_bits")) t9 = some vBSB := by
        have hBSB9 : evalOp (Op.ref .nat [BK, 1] "b_shift_bits") t9 = some vBSB := by
          simp [evalOp_ref, t9, t8, t7, t6, t5, t4, t3, BlockState.setReg]
        simp only [evalOp_natRequire_l, evalOp_lt_l, hBSB9, evalOp_constNat, Option.bind_some]
        rw [if_pos]
        rw [List.all_eq_true]
        intro ⟨ik, ⟨j0, u⟩⟩ _; cases u
        change decide (((sp * BK + ik.val) % 8) * 4 < 32) = Bool.true
        rw [decide_eq_true_eq]
        have : (sp * BK + ik.val) % 8 < 8 := Nat.mod_lt _ (by omega)
        omega
      obtain ⟨vIntB, hvIntB⟩ := evalOp_intBitAnd_intShiftRight_const 32 Broadcast.nil.consR.consSame
        (Op.ref .int [BK, BN] "b")
        ((Op.lt ComparableDType.nat Broadcast.scalarR
          (Op.ref .nat [BK, 1] "b_shift_bits") (Op.constNat 32)).natRequire
          (Op.ref .nat [BK, 1] "b_shift_bits")) 15 t9 vBi vBSB
        (by simp [evalOp_ref, t9, t8, t7, BlockState.setReg]) hReqBSB
      let t10 := t9.setReg "int_b" .int [BK, BN] vIntB
      have hB10 := stepStmt_assign_forall "int_b" ((Op.unsignedToInt 32
           (Op.bitAnd Broadcast.scalarR
             (Op.intToUnsigned 32
               (Op.intShiftRight Broadcast.nil.consR.consSame (Op.ref .int [BK, BN] "b")
                 ((Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [BK, 1] "b_shift_bits")
                   (Op.constNat 32)).natRequire (Op.ref .nat [BK, 1] "b_shift_bits"))))
             (Op.intToUnsigned 32 (Op.constInt 15))))) t9 vIntB hvIntB (by simp [Op.SafeAt])
      -- b11: int_bzp
      have hReqBZPSB : evalOp ((Op.lt ComparableDType.nat Broadcast.scalarR
          (Op.ref .nat [1, BN] "bzp_shift_bits") (Op.constNat 32)).natRequire
          (Op.ref .nat [1, BN] "bzp_shift_bits")) t10 = some vBZPSB := by
        have hBZPSB10 : evalOp (Op.ref .nat [1, BN] "bzp_shift_bits") t10 = some vBZPSB := by
          simp [evalOp_ref, t10, t9, t8, t7, t6, t5, t4, BlockState.setReg]
        simp only [evalOp_natRequire_l, evalOp_lt_l, hBZPSB10, evalOp_constNat, Option.bind_some]
        rw [if_pos]
        rw [List.all_eq_true]
        intro ⟨i0, ⟨jn, u⟩⟩ _; cases u
        change decide ((((pn * BN + jn.val) % N) % 8) * 4 < 32) = Bool.true
        rw [decide_eq_true_eq]
        have : ((pn * BN + jn.val) % N) % 8 < 8 := Nat.mod_lt _ (by omega)
        omega
      obtain ⟨vIntBzp, hvIntBzp⟩ := evalOp_intBitAnd_intShiftRight_const 32 Broadcast.nil.consSame.consR
        (Op.ref .int [BK, BN] "bzp")
        ((Op.lt ComparableDType.nat Broadcast.scalarR
          (Op.ref .nat [1, BN] "bzp_shift_bits") (Op.constNat 32)).natRequire
          (Op.ref .nat [1, BN] "bzp_shift_bits")) 15 t10 vBzp vBZPSB
        (by simp [evalOp_ref, t10, t9, BlockState.setReg]) hReqBZPSB
      let t11 := t10.setReg "int_bzp" .int [BK, BN] vIntBzp
      have hB11 := stepStmt_assign_forall "int_bzp" ((Op.unsignedToInt 32
           (Op.bitAnd Broadcast.scalarR
             (Op.intToUnsigned 32
               (Op.intShiftRight Broadcast.nil.consSame.consR (Op.ref .int [BK, BN] "bzp")
                 ((Op.lt ComparableDType.nat Broadcast.scalarR (Op.ref .nat [1, BN] "bzp_shift_bits")
                   (Op.constNat 32)).natRequire (Op.ref .nat [1, BN] "bzp_shift_bits"))))
             (Op.intToUnsigned 32 (Op.constInt 15))))) t10 vIntBzp hvIntBzp (by simp [Op.SafeAt])
      -- b12: b (.real)
      have hEvalBr : ∃ vBr, evalOp (Op.castFloat .real .real
          (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
            (Op.sub NumericDType.int Broadcast.nil.consSame.consSame
              (Op.ref .int [BK, BN] "int_b") (Op.ref .int [BK, BN] "int_bzp")).intToReal
            (Op.ref .real [BK, BN] "bs"))) t11 = some vBr ∧ FiniteTile vBr := by
        have h1 : evalOp (Op.ref .int [BK, BN] "int_b") t11 = some vIntB := by
          simp [evalOp_ref, t11, t10, BlockState.setReg]
        have h2 : evalOp (Op.ref .int [BK, BN] "int_bzp") t11 = some vIntBzp := by
          simp [evalOp_ref, t11, BlockState.setReg]
        have h3 : evalOp (Op.ref .real [BK, BN] "bs") t11 = some vBs := by
          simp [evalOp_ref, t11, t10, t9, t8, BlockState.setReg]
        have hMul : ∃ vm, evalOp (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
            (Op.sub NumericDType.int Broadcast.nil.consSame.consSame
              (Op.ref .int [BK, BN] "int_b") (Op.ref .int [BK, BN] "int_bzp")).intToReal
            (Op.ref .real [BK, BN] "bs")) t11 = some vm ∧ FiniteTile vm := by
          rw [evalOp_mul_l, evalOp_intToReal_l, evalOp_sub, h1]
          simp only [bind, Option.bind_some]
          rw [h2]; simp only [Option.bind_some]
          rw [h3]; exact ⟨_, rfl, fun _ => realMul_ne_bot WithBot.coe_ne_bot (hBsFin _)⟩
        obtain ⟨vm, hvm, hvmFin⟩ := hMul
        rw [evalOp_castFloat]; erw [hvm]; exact ⟨_, rfl, fun i => hvmFin i⟩
      obtain ⟨vBr, hvBr, hBrFin⟩ := hEvalBr
      let t12 := t11.setReg "b" .real [BK, BN] vBr
      have hB12 := stepStmt_assign_forall "b" ((Op.castFloat .real .real
           (Op.mul NumericDType.real Broadcast.nil.consSame.consSame
             (Op.sub NumericDType.int Broadcast.nil.consSame.consSame
               (Op.ref .int [BK, BN] "int_b") (Op.ref .int [BK, BN] "int_bzp")).intToReal
             (Op.ref .real [BK, BN] "bs")))) t11 vBr hvBr
        (by rw [safeAt_castFloat]; simp [Op.SafeAt])
      -- b13: accumulator
      have hEvalAcc : ∃ vAcc', evalOp (Op.add NumericDType.real Broadcast.nil.consSame.consSame
          (Op.ref .real [BM, BN] "accumulator")
          ((Op.ref .real [BM, BK] "a").dot (batch := [])
            (Op.castFloat .real .real (Op.ref .real [BK, BN] "b")))) t12 = some vAcc' ∧
            FiniteTile vAcc' := by
        have h1 : evalOp (Op.ref .real [BM, BN] "accumulator") t12 = some vAcc := by
          simp [evalOp_ref, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
            BlockState.setReg, hAcc_r]
        have h2 : evalOp (Op.ref .real [BM, BK] "a") t12 = some vA := by
          simp [evalOp_ref, t12, t11, t10, t9, t8, t7, t6, BlockState.setReg]
        have h3 : evalOp (Op.ref .real [BK, BN] "b") t12 = some vBr := by
          simp [evalOp_ref, t12, BlockState.setReg]
        exact evalOp_add_dot_castReal_finite h1 h2 h3 hAccFin hAFin hBrFin
      obtain ⟨vAcc', hvAcc', hAccFin'⟩ := hEvalAcc
      let t13 := t12.setReg "accumulator" .real [BM, BN] vAcc'
      have hB13 := stepStmt_assign_forall "accumulator" ((Op.add NumericDType.real Broadcast.nil.consSame.consSame (Op.ref .real [BM, BN] "accumulator")
           ((Op.ref .real [BM, BK] "a").dot (batch := [])
             (Op.castFloat .real .real (Op.ref .real [BK, BN] "b"))))) t12 vAcc' hvAcc'
        (by rw [Op.SafeAt]; refine ⟨by rw [Op.SafeAt]; trivial, ?_⟩
            erw [safeAt_dot]; refine ⟨by unfold Op.SafeAt; trivial, ?_⟩
            erw [safeAt_castFloat]; unfold Op.SafeAt; trivial)
      -- b14: a_ptrs += BK * 1 * sak
      let t14 := t13.setReg "a_ptrs" .ptr [BM, BK] (mkAP (k + 1))
      have hB14 := stepStmt_assign_forall "a_ptrs" ((Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BM, BK] "a_ptrs")
           (Op.mul NumericDType.nat Broadcast.nil
             (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S)) (Op.constNat sak)))) t13 (mkAP (k + 1)) (by
        have hAP13 : evalOp (Op.ref .ptr [BM, BK] "a_ptrs") t13 = some (mkAP k) := by
          simp [evalOp_ref, t13, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
            BlockState.setReg, hAP_r]
        simp only [evalOp_ptrAdd_l, evalOp_mul_l, hAP13, evalOp_constNat, Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨im, ⟨ik, u⟩⟩; cases u
        simp only [Tile.ptrAdd, Tile.bop, NumericDType.mul, Tile.scalar, mkAP,
          Broadcast.leftIndex, Broadcast.rightIndex]
        congr 1; ring) (by simp [Op.SafeAt])
      -- b15: b_ptrs += (BK * 1 * sbk) / 8
      let t15 := t14.setReg "b_ptrs" .ptr [BK, BN] (mkBP (k + 1))
      have hB15 := stepStmt_assign_forall "b_ptrs" ((Op.ptrAdd Broadcast.scalarR (Op.ref .ptr [BK, BN] "b_ptrs")
           (Op.tritonDiv IntegralDType.nat Broadcast.nil
             (Op.mul NumericDType.nat Broadcast.nil
               (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S)) (Op.constNat sbk))
             (Op.constNat 8)))) t14 (mkBP (k + 1)) (by
        have hBP14 : evalOp (Op.ref .ptr [BK, BN] "b_ptrs") t14 = some (mkBP k) := by
          simp [evalOp_ref, t14, t13, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
            BlockState.setReg, hBP_r]
        simp only [evalOp_ptrAdd_l, evalOp_floorDiv_l, evalOp_mul_l, hBP14, evalOp_constNat,
          Option.bind_some]
        apply congrArg some; apply Tile.ext; intro ⟨ik, ⟨jn, u⟩⟩; cases u
        simp only [Tile.ptrAdd, Tile.bop, NumericDType.mul, IntegralDType.floorDiv, Tile.scalar, mkBP,
          Broadcast.leftIndex, Broadcast.rightIndex]
        congr 1
        change ((sp * BK + ik.val + k * BK * S) / 8) * sbk + ((pn * BN + jn.val) % N) * sbn +
          (BK * S * sbk) / 8 =
          ((sp * BK + ik.val + (k + 1) * BK * S) / 8) * sbk + ((pn * BN + jn.val) % N) * sbn
        rw [hStepB]
        have hDiv : (sp * BK + ik.val + (k + 1) * BK * S) / 8 = (sp * BK + ik.val + k * BK * S) / 8 + qK * S := by
          have hEq : sp * BK + ik.val + (k + 1) * BK * S = (sp * BK + ik.val + k * BK * S) + 8 * (qK * S) := by
            have hStep : (k + 1) * BK * S = k * BK * S + 8 * (qK * S) := by rw [hqK]; ring
            omega
          rw [hEq, Nat.add_mul_div_left _ _ (by omega)]
        rw [hDiv, Nat.add_mul]
        ring) (by simp [Op.SafeAt])
      have hInv' : Inv (k + 1) t15 := by
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ⟨vAcc', ?_, hAccFin'⟩⟩ <;>
          simp [t15, t14, t13, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
            BlockState.setReg, hpm_r, hpn_r, hOBN_r, hOK_r]
      have ht15Mem : t15.mem = stx.mem := by
        simp only [t15, t14, t13, t12, t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
          BlockState.setReg]
      refine ⟨t15, ?_, ht15Mem, hInv', ?_⟩
      · have hB6 : stepStmt (Stmt.assign .real [BM, BK] "a" (Op.load .real (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                (Op.expandDim 0 (Op.ref .bool [BK] "k_mask")))
              ((Op.const 0).broadcast [BM, BK])))) t5 = some t6 := by
          rw [stepStmt]; simp [hLoadA, t6]
        have hB7 : stepStmt (Stmt.assign .int [BK, BN] "b" (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
              ((Op.constInt 0).broadcast [BK, BN])))) t6 = some t7 := by
          rw [stepStmt]; simp [hLoadB, t7]
        have hB8 : stepStmt (Stmt.assign .real [BK, BN] "bs" (Op.load .real (MemAccess.ptr (Op.ref .ptr [BK, BN] "bs_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
              ((Op.const 0).broadcast [BK, BN])))) t7 = some t8 := by
          rw [stepStmt]; simp [hLoadBs, t8]
        have hB9 : stepStmt (Stmt.assign .int [BK, BN] "bzp" (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "bzp_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
              ((Op.constInt 0).broadcast [BK, BN])))) t8 = some t9 := by
          rw [stepStmt]; simp [hLoadBzp, t9]
        dsimp only [loopBody]
        rw [stepStmts.cons_some hB1.1, stepStmts.cons_some hB2.1]
        erw [stepStmts.cons_some hB3.1, stepStmts.cons_some hB4.1]
        rw [stepStmts.cons_some hB5.1]
        erw [stepStmts.cons_some hB6, stepStmts.cons_some hB7,
             stepStmts.cons_some hB8, stepStmts.cons_some hB9]
        rw [stepStmts.cons_some hB10.1, stepStmts.cons_some hB11.1]
        erw [stepStmts.cons_some hB12.1, stepStmts.cons_some hB13.1]
        rw [stepStmts.cons_some hB14.1, stepStmts.cons_some hB15.1]
        exact stepStmts.nil
      · intro m' hAg'
        have hB6' : stepStmt (Stmt.assign .real [BM, BK] "a" (Op.load .real (MemAccess.ptr (Op.ref .ptr [BM, BK] "a_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BM, BK] Broadcast.nil.consSame.consL.leftIndex
                (Op.expandDim 0 (Op.ref .bool [BK] "k_mask")))
              ((Op.const 0).broadcast [BM, BK])))) { t5 with mem := m' } =
            some { t6 with mem := m' } := by
          rw [stepStmt]; simp only [hLoadAM m' hAg', t6, BlockState.setReg]; rfl
        have hB7' : stepStmt (Stmt.assign .int [BK, BN] "b" (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "b_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
              ((Op.constInt 0).broadcast [BK, BN])))) { t6 with mem := m' } =
            some { t7 with mem := m' } := by
          rw [stepStmt]; simp only [hLoadBM m' hAg', t7, BlockState.setReg]; rfl
        have hB8' : stepStmt (Stmt.assign .real [BK, BN] "bs" (Op.load .real (MemAccess.ptr (Op.ref .ptr [BK, BN] "bs_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
              ((Op.const 0).broadcast [BK, BN])))) { t7 with mem := m' } =
            some { t8 with mem := m' } := by
          rw [stepStmt]; simp only [hLoadBsM m' hAg', t8, BlockState.setReg]; rfl
        have hB9' : stepStmt (Stmt.assign .int [BK, BN] "bzp" (Op.load .int (MemAccess.ptr (Op.ref .ptr [BK, BN] "bzp_ptrs"))
            (MaskOpt.maskOther
              (Op.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
                (Op.expandDim 1 (Op.ref .bool [BK] "k_mask")))
              ((Op.constInt 0).broadcast [BK, BN])))) { t8 with mem := m' } =
            some { t9 with mem := m' } := by
          rw [stepStmt]; simp only [hLoadBzpM m' hAg', t9, BlockState.setReg]; rfl
        have hT0m : ({ stx with mem := m' }.setReg "k" .nat [] (Tile.scalar k)) =
            { t0 with mem := m' } := rfl
        dsimp only [loopBody]
        rw [hT0m, stepStmts.cons_some (hB1.2 m'), stepStmts.cons_some (hB2.2 m')]
        erw [stepStmts.cons_some (hB3.2 m'), stepStmts.cons_some (hB4.2 m')]
        rw [stepStmts.cons_some (hB5.2 m')]
        erw [stepStmts.cons_some hB6', stepStmts.cons_some hB7',
             stepStmts.cons_some hB8', stepStmts.cons_some hB9']
        rw [stepStmts.cons_some (hB10.2 m'), stepStmts.cons_some (hB11.2 m')]
        erw [stepStmts.cons_some (hB12.2 m'), stepStmts.cons_some (hB13.2 m')]
        rw [stepStmts.cons_some (hB14.2 m'), stepStmts.cons_some (hB15.2 m')]
        exact stepStmts.nil
    obtain ⟨sLoop, hLoop, hLoopMem, hLoopInv, hLoopM⟩ :=
      stepForRangeAux_readonly "k" loopBody
        (readDomS a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S idx)
        Inv nKS hLoopStep 0 s17 (Nat.zero_le _) hInv0
    rcases hLoopInv with ⟨hpm_l, hpn_l, _, _, _, _, ⟨vAccF, hAcc_l, hAccFinF⟩⟩
    have hKStop : ∀ (stx : BlockState),
        evalOp (Op.div NumericDType.nat Broadcast.nil
          (Op.sub NumericDType.nat Broadcast.nil
            (Op.add NumericDType.nat Broadcast.nil (Op.constNat K)
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S)))
            (Op.constNat 1))
          (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S))) stx =
          some (Tile.scalar nKS) := by
      intro stx
      simp [-Tile.scalar_eta, Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.mul,
        NumericDType.div, Tile.scalar, nKS, cdiv]
    have hLoopStmt : stepStmt (Stmt.forRangeDyn "k" (Op.constNat 0)
        (Op.div NumericDType.nat Broadcast.nil
          (Op.sub NumericDType.nat Broadcast.nil
            (Op.add NumericDType.nat Broadcast.nil (Op.constNat K)
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S)))
            (Op.constNat 1))
          (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S)))
        (Op.constNat 1) loopBody) s17 = some sLoop := by
      rw [stepStmt]; simp only [evalOp_constNat, hKStop s17, Tile.scalar]; exact hLoop
    -- 19: c
    have hEvalC : ∃ vC, evalOp (Op.castFloat .real .real (Op.ref .real [BM, BN] "accumulator")) sLoop = some vC ∧
        FiniteTile vC := by
      have hAccL : evalOp (Op.ref .real [BM, BN] "accumulator") sLoop = some vAccF := by
        simp [evalOp_ref, hAcc_l]
      simp only [evalOp_castFloat_real_real, hAccL, Option.bind_some]
      exact ⟨_, rfl, fun i => hAccFinF i⟩
    obtain ⟨vC, hvC, hCFin⟩ := hEvalC
    let s19 := sLoop.setReg "c" .real [BM, BN] vC
    have ⟨hS19, hS19'⟩ := stepStmt_assign_forall "c" (Op.castFloat FloatDType.real FloatDType.real (Op.ref TileDType.real [BM, BN] "accumulator")) sLoop vC hvC
      (by rw [safeAt_castFloat]; simp [Op.SafeAt])
    -- 20: offs_cm
    let vOCM : Tile .nat [BM] := ⟨fun ⟨im, _⟩ => pm * BM + im.val⟩
    let s20 := s19.setReg "offs_cm" .nat [BM] vOCM
    have ⟨hS20, hS20'⟩ := stepStmt_assign_forall "offs_cm" (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_m") (Op.constNat BM)) (Op.arange BM)) s19 vOCM (by
      have hpm19 : evalOp (Op.ref .nat [] "pid_m") s19 = some (Tile.scalar pm) := by
        simp [evalOp_ref, s19, BlockState.setReg, hpm_l]
      simp only [evalOp_add_l, evalOp_mul_l, hpm19, evalOp_constNat, evalOp_arange, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro ⟨im, u⟩; cases u; rfl) (by simp [Op.SafeAt])
    -- 21: offs_cn
    let vOCN : Tile .nat [BN] := ⟨fun ⟨jn, _⟩ => pn * BN + jn.val⟩
    let s21 := s20.setReg "offs_cn" .nat [BN] vOCN
    have ⟨hS21, hS21'⟩ := stepStmt_assign_forall "offs_cn" (Op.add NumericDType.nat Broadcast.scalarL (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "pid_n") (Op.constNat BN)) (Op.arange BN)) s20 vOCN (by
      have hpn20 : evalOp (Op.ref .nat [] "pid_n") s20 = some (Tile.scalar pn) := by
        simp [evalOp_ref, s20, s19, BlockState.setReg, hpn_l]
      simp only [evalOp_add_l, evalOp_mul_l, hpn20, evalOp_constNat, evalOp_arange, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro ⟨jn, u⟩; cases u; rfl) (by simp [Op.SafeAt])
    -- 22: c_ptrs
    let vCP : Tile .ptr [BM, BN] :=
      ⟨fun ⟨im, ⟨jn, _⟩⟩ => (c_ptr, scm * (pm * BM + im.val) + scn * (pn * BN + jn.val))⟩
    let s22 := s21.setReg "c_ptrs" .ptr [BM, BN] vCP
    have ⟨hS22, hS22'⟩ := stepStmt_assign_forall "c_ptrs" (Op.ptrAdd Broadcast.scalarL (Op.ptrBase c_ptr) (Op.add NumericDType.nat Broadcast.nil.consL.consR (Op.mul NumericDType.nat Broadcast.scalarL (Op.constNat scm) (Op.expandDim (shape := [BM]) 1 (Op.ref TileDType.nat [BM] "offs_cm"))) (Op.mul NumericDType.nat Broadcast.scalarL (Op.constNat scn) (Op.expandDim (shape := [BN]) 0 (Op.ref TileDType.nat [BN] "offs_cn"))))) s21 vCP (by
      have hOCM21 : evalOp (Op.ref .nat [BM] "offs_cm") s21 = some vOCM := by
        simp [evalOp_ref, s21, s20, BlockState.setReg]
      have hOCN21 : evalOp (Op.ref .nat [BN] "offs_cn") s21 = some vOCN := by
        simp [evalOp_ref, s21, BlockState.setReg]
      simp only [evalOp_ptrAdd_l, evalOp_ptrBase_l, evalOp_add_l, evalOp_mul_l,
        evalOp_expandDim_1, evalOp_expandDim_0, hOCM21, hOCN21, evalOp_constNat, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u
      simp only [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, Tile.scalar,
        vOCM, vOCN, vCP, Broadcast.leftIndex, Broadcast.rightIndex, Nat.zero_add, Region.cast]) (by simp [Op.SafeAt])
    -- 23: c_mask
    let vCM : Tile .bool [BM, BN] :=
      ⟨fun ⟨im, ⟨jn, _⟩⟩ => decide (pm * BM + im.val < M) && decide (pn * BN + jn.val < N)⟩
    let s23 := s22.setReg "c_mask" .bool [BM, BN] vCM
    have ⟨hS23, hS23'⟩ := stepStmt_assign_forall "c_mask" (Op.boolAnd Broadcast.nil.consL.consR (Op.lt ComparableDType.nat Broadcast.scalarR (Op.expandDim (shape := [BM]) 1 (Op.ref TileDType.nat [BM] "offs_cm")) (Op.constNat M)) (Op.lt ComparableDType.nat Broadcast.scalarR (Op.expandDim (shape := [BN]) 0 (Op.ref TileDType.nat [BN] "offs_cn")) (Op.constNat N))) s22 vCM (by
      have hOCM22 : evalOp (Op.ref .nat [BM] "offs_cm") s22 = some vOCM := by
        simp [evalOp_ref, s22, s21, s20, BlockState.setReg]
      have hOCN22 : evalOp (Op.ref .nat [BN] "offs_cn") s22 = some vOCN := by
        simp [evalOp_ref, s22, s21, BlockState.setReg]
      simp only [evalOp_boolAnd_l, evalOp_lt_l, evalOp_expandDim_1, evalOp_expandDim_0,
        hOCM22, hOCN22, evalOp_constNat, Option.bind_some]
      apply congrArg some; apply Tile.ext; intro ⟨im, ⟨jn, u⟩⟩; cases u; rfl) (by simp [Op.SafeAt])    -- 24: ifThenElse (S == 1) [store] [atomicAdd]; `2 ≤ S` takes the atomic branch
    classical
    let body (acc : BlockState) (i : TileIndex [BM, BN]) : BlockState :=
      if vCM.data i then
        acc.writeMemTyped .real (vCP.data i).1 (vCP.data i).2
          (NumericDType.real.add (acc.readMemValue .real (vCP.data i).1 (vCP.data i).2) (vC.data i))
      else acc
    have hAtom : ∀ m, stepStmt (Stmt.atomicAdd NumericDType.real [BM, BN]
        (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
        (Op.ref .real [BM, BN] "c") (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask")))
        { s23 with mem := m } =
        some ((TileShape.allIndices [BM, BN]).foldl body { s23 with mem := m }) := by
      intro m
      have hp : evalOp (Op.ref .ptr [BM, BN] "c_ptrs") { s23 with mem := m } = some vCP := by
        simp [evalOp_ref, s23, s22, BlockState.setReg]
      have hv : evalOp (Op.ref .real [BM, BN] "c") { s23 with mem := m } = some vC := by
        simp [evalOp_ref, s23, s22, s21, s20, s19, BlockState.setReg]
      have hm : evalOp (Op.ref .bool [BM, BN] "c_mask") { s23 with mem := m } = some vCM := by
        simp [evalOp_ref, s23, BlockState.setReg]
      rw [stepStmt]; simp [hp, hv, hm, body]
    have hIf' : ∀ m, stepStmt (Stmt.ifThenElse
        (Op.eq ComparableDType.nat Broadcast.nil (Op.constNat S) (Op.constNat 1))
        [Stmt.store .real [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
          (Op.ref .real [BM, BN] "c") (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))]
        [Stmt.atomicAdd NumericDType.real [BM, BN] (MemAccess.ptr (Op.ref .ptr [BM, BN] "c_ptrs"))
          (Op.ref .real [BM, BN] "c") (MaskOpt.mask (Op.ref .bool [BM, BN] "c_mask"))])
        { s23 with mem := m } =
        some ((TileShape.allIndices [BM, BN]).foldl body { s23 with mem := m }) := by
      intro m
      have hS1ne : decide (S = 1) = Bool.false := by simp; omega
      rw [stepStmt]
      simp only [evalOp_eq_l, evalOp_constNat, Option.bind_some, Tile.cop, ComparableDType.eq,
        Tile.scalar, hS1ne]
      rw [stepStmts.cons_some (hAtom m)]; exact stepStmts.nil
    let w : Nat → WithBot ℝ := fun o =>
      if h : ∃ i, vCM.data i = Bool.true ∧ vCP.data i = (c_ptr, o) then vC.data h.choose
      else ((0 : ℝ) : WithBot ℝ)
    have hwfin : ∀ o, w o ≠ ⊥ := by
      intro o; simp only [w]; split
      · exact hCFin _
      · exact WithBot.coe_ne_bot
    have hInj : ∀ i j : TileIndex [BM, BN], vCM.data i = Bool.true → vCM.data j = Bool.true →
        vCP.data i = vCP.data j → i = j := by
      intro ⟨im₁, ⟨jn₁, u₁⟩⟩ ⟨im₂, ⟨jn₂, u₂⟩⟩ h₁ h₂ hp
      cases u₁; cases u₂
      simp only [vCM, Bool.and_eq_true, decide_eq_true_eq] at h₁ h₂
      have ho : scm * (pm * BM + im₁.val) + scn * (pn * BN + jn₁.val) =
          scm * (pm * BM + im₂.val) + scn * (pn * BN + jn₂.val) := congrArg Prod.snd hp
      have hrc := hLayout _ _ _ _ h₁.1 h₁.2 h₂.1 h₂.2 (by
        calc (pm * BM + im₁.val) * scm + (pn * BN + jn₁.val) * scn
            = scm * (pm * BM + im₁.val) + scn * (pn * BN + jn₁.val) := by ring
          _ = scm * (pm * BM + im₂.val) + scn * (pn * BN + jn₂.val) := ho
          _ = (pm * BM + im₂.val) * scm + (pn * BN + jn₂.val) * scn := by ring)
      have him : im₁ = im₂ := Fin.ext (Nat.add_left_cancel hrc.1)
      have hjn : jn₁ = jn₂ := Fin.ext (Nat.add_left_cancel hrc.2)
      subst him; subst hjn; rfl
    have hval : ∀ i ∈ TileShape.allIndices [BM, BN], vCM.data i = Bool.true →
        vC.data i = w (vCP.data i).2 := by
      intro i _ hi
      have hreg : (vCP.data i).1 = c_ptr := by obtain ⟨im, ⟨jn, u⟩⟩ := i; rfl
      have hex : ∃ j, vCM.data j = Bool.true ∧ vCP.data j = (c_ptr, (vCP.data i).2) :=
        ⟨i, hi, Prod.ext hreg rfl⟩
      simp only [w, dif_pos hex]
      have hc := hex.choose_spec
      rw [hInj _ _ hc.1 hi (hc.2.trans (Prod.ext hreg.symm rfl))]
    have hCov : ∀ r o, ownS c_ptr M N scm scn BM BN GM S idx (r, o) ↔
        ∃ i ∈ TileShape.allIndices [BM, BN], vCM.data i = Bool.true ∧ vCP.data i = (r, o) := by
      intro r o
      constructor
      · intro ⟨hr, im, jn, hm, hn, ho⟩
        refine ⟨⟨im, ⟨jn, PUnit.unit⟩⟩, TileShape.mem_allIndices _ _, ?_, ?_⟩
        · simp [vCM, pm, pn, nM, nN, pid, hm, hn]
        · simp only [vCP, pm, pn, nM, nN, pid]
          exact Prod.ext hr.symm (by rw [ho, Nat.mul_comm scm, Nat.mul_comm scn])
      · intro ⟨⟨im, ⟨jn, u⟩⟩, _, hact, hp⟩
        cases u
        simp only [vCM, Bool.and_eq_true, decide_eq_true_eq] at hact
        refine ⟨(congrArg Prod.fst hp).symm, im, jn, hact.1, hact.2, ?_⟩
        rw [← congrArg Prod.snd hp]
        simp only [vCP]; rw [Nat.mul_comm scm, Nat.mul_comm scn]
    refine ⟨w, hwfin, fun m hAgree => ?_⟩
    have hAgree0 : ∀ r o, readDomS a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn
        sbzpk sbzpn gs BM BN BK GM S idx (r, o) → m r o = st0.mem r o := by
      intro r o h; rw [hAgree r o h]; simp [st0]
    have hLoopStmt' : stepStmt (Stmt.forRangeDyn "k" (Op.constNat 0)
        (Op.div NumericDType.nat Broadcast.nil
          (Op.sub NumericDType.nat Broadcast.nil
            (Op.add NumericDType.nat Broadcast.nil (Op.constNat K)
              (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S)))
            (Op.constNat 1))
          (Op.mul NumericDType.nat Broadcast.nil (Op.constNat BK) (Op.constNat S)))
        (Op.constNat 1) loopBody) { s17 with mem := m } = some { sLoop with mem := m } := by
      rw [stepStmt]; simp only [evalOp_constNat, hKStop { s17 with mem := m }, Tile.scalar]
      exact hLoopM m (by
        simpa [s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
          BlockState.setReg] using hAgree0)
    refine ⟨(TileShape.allIndices [BM, BN]).foldl body { s23 with mem := m }, ?_, ?_⟩
    · rw [stepStmts.cons_some (hS1' m), stepStmts.cons_some (hS2' m), stepStmts.cons_some (hS3' m),
          stepStmts.cons_some (hS4' m), stepStmts.cons_some (hS5' m), stepStmts.cons_some (hS6' m),
          stepStmts.cons_some (hS7' m), stepStmts.cons_some (hS8' m), stepStmts.cons_some (hS9' m),
          stepStmts.cons_some (hS10' m), stepStmts.cons_some (hS11' m), stepStmts.cons_some (hS12' m),
          stepStmts.cons_some (hS13' m), stepStmts.cons_some (hS14' m)]
      erw [stepStmts.cons_some (hS15' m), stepStmts.cons_some (hS16' m)]
      rw [stepStmts.cons_some (hS17' m)]
      erw [stepStmts.cons_some hLoopStmt', stepStmts.cons_some (hS19' m),
        stepStmts.cons_some (hS20' m)]
      rw [stepStmts.cons_some (hS21' m)]
      erw [stepStmts.cons_some (hS22' m), stepStmts.cons_some (hS23' m)]
      rw [stepStmts.cons_some (hIf' m)]
      exact stepStmts.nil
    · funext r o
      rw [foldl_atomicAdd_real_unique vCP vC vCM w (TileShape.allIndices [BM, BN])
        { s23 with mem := m } (TileShape.allIndices_nodup _) (fun i _ j _ => hInj i j) hval r o]
      unfold atomicUpdate
      by_cases hown : ownS c_ptr M N scm scn BM BN GM S idx (r, o)
      · rw [if_pos ((hCov r o).mp hown), if_pos hown]
      · rw [if_neg (fun h => hown ((hCov r o).mpr h)), if_neg hown]

end Row9Int4MatmulSplitK

namespace AtomicSplitK

/-- Program-granularity sequential launch on shared memory: the programs of `l` run one after
another, each from the launch registers of `s` and the memory left by its predecessors. -/
noncomputable def seqLaunch (k : Kernel) {g : Grid} (s : BlockState) :
    List (GridIndex g) → (RegionName → Nat → MemCell) → Option (RegionName → Nat → MemCell)
  | [], m => some m
  | idx :: l, m =>
      (exec k { s.withGridIndex idx with mem := m }).bind fun F => seqLaunch k s l F.mem

/-- If every program is an atomic update of its footprint `P idx` by a contribution read from
`Rd idx`, and no footprint meets any read domain, then a sequential launch in any order is the
fold of the updates. -/
theorem seqLaunch_eq_foldl {k : Kernel} {g : Grid} {s : BlockState}
    (P Rd : GridIndex g → WriteFootprint) (w : GridIndex g → Nat → WithBot ℝ)
    (hProg : ∀ idx m, (∀ r o, Rd idx (r, o) → m r o = s.mem r o) →
      ∃ F, exec k { s.withGridIndex idx with mem := m } = some F ∧
        F.mem = atomicUpdate (P idx) (w idx) m)
    (hRW : ∀ idx idx' r o, Rd idx (r, o) → ¬ P idx' (r, o)) :
    ∀ (l : List (GridIndex g)) (m : RegionName → Nat → MemCell),
      (∀ idx r o, Rd idx (r, o) → m r o = s.mem r o) →
      seqLaunch k s l m = some (l.foldl (fun m idx => atomicUpdate (P idx) (w idx) m) m)
  | [], _, _ => rfl
  | idx :: l, m, hm => by
      classical
      obtain ⟨F, hF, hFm⟩ := hProg idx m (hm idx)
      have hm' : ∀ idx' r o, Rd idx' (r, o) → F.mem r o = s.mem r o := by
        intro idx' r o hr
        rw [hFm]; unfold atomicUpdate
        rw [if_neg (hRW idx' idx r o hr)]
        exact hm idx' r o hr
      rw [seqLaunch, hF, Option.bind_some, seqLaunch_eq_foldl P Rd w hProg hRW l F.mem hm', hFm,
        List.foldl_cons]

/-- Under the hypotheses of `seqLaunch_eq_foldl` and finite contributions, every order of the
programs gives the same final memory. -/
theorem seqLaunch_perm {k : Kernel} {g : Grid} {s : BlockState}
    (P Rd : GridIndex g → WriteFootprint) (w : GridIndex g → Nat → WithBot ℝ)
    (hfin : ∀ idx o, w idx o ≠ ⊥)
    (hProg : ∀ idx m, (∀ r o, Rd idx (r, o) → m r o = s.mem r o) →
      ∃ F, exec k { s.withGridIndex idx with mem := m } = some F ∧
        F.mem = atomicUpdate (P idx) (w idx) m)
    (hRW : ∀ idx idx' r o, Rd idx (r, o) → ¬ P idx' (r, o))
    {l₁ l₂ : List (GridIndex g)} (hp : l₁.Perm l₂) :
    seqLaunch k s l₁ s.mem = seqLaunch k s l₂ s.mem := by
  rw [seqLaunch_eq_foldl P Rd w hProg hRW l₁ s.mem (fun _ _ _ _ => rfl),
    seqLaunch_eq_foldl P Rd w hProg hRW l₂ s.mem (fun _ _ _ _ => rfl)]
  congr 1
  exact hp.foldl_eq' (fun x _ y _ z => atomicUpdate_comm (P y) (P x) (hfin y) (hfin x) _) _

end AtomicSplitK

namespace Row9Int4MatmulSplitK

open VeriTile.Bench.Repairs.Int4Matmul.KernelSource
open AtomicSplitK

/-- In-bounds output tile: every cell of `ownS idx` is in `c_ptr` below `stride2DExtent`. -/
theorem int4_matmul_splitK_foot_inBounds (c_ptr : RegionName) (M N scm scn BM BN GM S : Nat)
    (hStrides : Valid2DStrides M N scm scn) :
    ∀ idx r o, ownS c_ptr M N scm scn BM BN GM S idx (r, o) →
      r = c_ptr ∧ o < stride2DExtent M N scm scn := by
  intro idx r o ⟨hr, _, _, hm, hn, ho⟩
  exact ⟨hr, by dsimp only at ho; rw [ho]; exact hStrides.offset_lt hm hn⟩

/-- Whole-grid structural contract of `int4_matmul` for `SPLIT_K = S ≥ 2` (the `tl.atomic_add`
path), stated directly on the quoted source kernel. Every program `(pid, sp)` is an atomic update
of its masked output tile by a finite contribution that depends only on its K-slice read domain.
Under program-granularity sequential launch, every order of the `cdiv M BM * cdiv N BN * S`
programs yields the same memory, namely the fold of these commuting updates; cells outside all
tiles are unchanged, and every tile cell is in bounds. No floating-point value is claimed. -/
theorem int4_matmul_splitK_structural (a_ptr b_ptr c_ptr bs_ptr bzp_ptr : RegionName)
    (M N K sam sak sbk sbn scm scn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S : Nat)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < BM) (hBN : 0 < BN) (hBK : 0 < BK)
    (hGM : 0 < GM) (hgs : 0 < gs) (hBK8 : 8 ∣ BK) (hS : 2 ≤ S)
    (hStrides : Valid2DStrides M N scm scn)
    (hca : c_ptr ≠ a_ptr) (hcb : c_ptr ≠ b_ptr) (hcs : c_ptr ≠ bs_ptr) (hcz : c_ptr ≠ bzp_ptr)
    (s : BlockState) :
    let k := (sourceKernel a_ptr b_ptr c_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn scm scn
      sbsk sbsn sbzpk sbzpn gs BM BN BK GM S).toAlgKernel
    let own := ownS c_ptr M N scm scn BM BN GM S
    let rd := readDomS a_ptr b_ptr bs_ptr bzp_ptr M N K sam sak sbk sbn sbsk sbsn sbzpk sbzpn
      gs BM BN BK GM S
    ∃ w : GridIndex ⟨[cdiv M BM * cdiv N BN, S]⟩ → Nat → WithBot ℝ,
      (∀ idx o, w idx o ≠ ⊥) ∧
      (∀ idx m, (∀ r o, rd idx (r, o) → m r o = s.mem r o) →
        ∃ F, exec k { s.withGridIndex idx with mem := m } = some F ∧
          F.mem = atomicUpdate (own idx) (w idx) m) ∧
      (∀ l : List (GridIndex ⟨[cdiv M BM * cdiv N BN, S]⟩), seqLaunch k s l s.mem =
        some (l.foldl (fun m idx => atomicUpdate (own idx) (w idx) m) s.mem)) ∧
      (∀ l₁ l₂ : List (GridIndex ⟨[cdiv M BM * cdiv N BN, S]⟩), l₁.Perm l₂ → seqLaunch k s l₁ s.mem = seqLaunch k s l₂ s.mem) ∧
      (∀ (l : List (GridIndex ⟨[cdiv M BM * cdiv N BN, S]⟩)) r o, (∀ idx ∈ l, ¬ own idx (r, o)) →
        seqLaunch k s l s.mem = some (l.foldl (fun m idx => atomicUpdate (own idx) (w idx) m) s.mem) ∧
        (l.foldl (fun m idx => atomicUpdate (own idx) (w idx) m) s.mem) r o = s.mem r o) ∧
      (∀ idx r o, own idx (r, o) → r = c_ptr ∧ o < stride2DExtent M N scm scn) := by
  intro k own rd
  classical
  have hProg := fun idx => int4_matmul_splitK_program a_ptr b_ptr c_ptr bs_ptr bzp_ptr
    M N K sam sak sbk sbn scm scn sbsk sbsn sbzpk sbzpn gs BM BN BK GM S
    hM hN hBM hBN hBK hGM hgs hBK8 hS hStrides s idx
  let w := fun idx => (hProg idx).choose
  have hfin : ∀ idx o, w idx o ≠ ⊥ := fun idx => (hProg idx).choose_spec.1
  have hP : ∀ idx m, (∀ r o, rd idx (r, o) → m r o = s.mem r o) →
      ∃ F, exec k { s.withGridIndex idx with mem := m } = some F ∧
        F.mem = atomicUpdate (own idx) (w idx) m :=
    fun idx m hm => (hProg idx).choose_spec.2 m hm
  have hRW : ∀ idx idx' r o, rd idx (r, o) → ¬ own idx' (r, o) := by
    intro idx idx' r o hrd ⟨hr, _⟩
    dsimp only at hr
    subst hr
    rcases hrd with (⟨h, _⟩ | ⟨h, _⟩) | (⟨h, _⟩ | ⟨h, _⟩)
    · exact hca h
    · exact hcb h
    · exact hcs h
    · exact hcz h
  have hEq := seqLaunch_eq_foldl own rd w hP hRW
  refine ⟨w, hfin, hP, fun l => hEq l s.mem (fun _ _ _ _ => rfl),
    fun l₁ l₂ hp => seqLaunch_perm own rd w hfin hP hRW hp, fun l r o hout => ?_,
    int4_matmul_splitK_foot_inBounds c_ptr M N scm scn BM BN GM S hStrides⟩
  refine ⟨hEq l s.mem (fun _ _ _ _ => rfl), ?_⟩
  have hfold : ∀ (l' : List (GridIndex ⟨[cdiv M BM * cdiv N BN, S]⟩)) m,
      (∀ idx ∈ l', ¬ own idx (r, o)) →
      (l'.foldl (fun m idx => atomicUpdate (own idx) (w idx) m) m) r o = m r o := by
    intro l'
    induction l' with
    | nil => intro m _; rfl
    | cons hd tl ih =>
      intro m hn
      rw [List.foldl_cons, ih _ (fun idx hi => hn idx (List.mem_cons_of_mem _ hi))]
      unfold atomicUpdate
      rw [if_neg (hn hd List.mem_cons_self)]
  exact hfold l s.mem hout

end Row9Int4MatmulSplitK

/-- Grid index `(a, b)` of a 2D grid (witness helper). -/
private def splitIdx2 {n₀ n₁ : Nat} (a b : Nat) (ha : a < n₀) (hb : b < n₁) : GridIndex ⟨[n₀, n₁]⟩
  | ⟨0, _⟩ => ⟨a, ha⟩
  | ⟨1, _⟩ => ⟨b, hb⟩
  | ⟨_ + 2, hk⟩ => absurd hk (by simp [Grid.rank])

private theorem splitIdx2_pid0 {n₀ n₁ a b : Nat} (ha : a < n₀) (hb : b < n₁) :
    (splitIdx2 a b ha hb).toPids 0 = a := by
  simp [GridIndex.toPids, splitIdx2, Grid.rank]

private theorem splitIdx2_pid1 {n₀ n₁ a b : Nat} (ha : a < n₀) (hb : b < n₁) :
    (splitIdx2 a b ha hb).toPids 1 = b := by
  simp [GridIndex.toPids, splitIdx2, Grid.rank]

/-- Zero-binder non-vacuity witness for Row 9 with `SPLIT_K = 2` (`4×4` output, `K = 16`,
`BK = 8`, `2×2` tiles). The two split programs `(0, 0)` and `(0, 1)` of tile `(0, 0)` both add
into cell `C[0]`, they read disjoint K-slices (`A[0]` is read only by split 0, `A[8]` only by
split 1), both launch orders give the same memory, and a cell outside every tile is unchanged. -/
theorem witness_int4_matmul_splitK :
    let k := (VeriTile.Bench.Repairs.Int4Matmul.KernelSource.sourceKernel
      "A" "B" "C" "BS" "BZP" 4 4 16 16 1 4 1 4 1 4 1 1 1 4 2 2 8 2 2).toAlgKernel
    let s := witnessState0
    let p0 : GridIndex ⟨[cdiv 4 2 * cdiv 4 2, 2]⟩ := splitIdx2 0 0 (by unfold cdiv; omega) (by omega)
    let p1 : GridIndex ⟨[cdiv 4 2 * cdiv 4 2, 2]⟩ := splitIdx2 0 1 (by unfold cdiv; omega) (by omega)
    let own := Row9Int4MatmulSplitK.ownS "C" 4 4 4 1 2 2 2 2
    let rd := Row9Int4MatmulSplitK.readDomS "A" "B" "BS" "BZP" 4 4 16 16 1 4 1 4 1 1 1 4 2 2 8 2 2
    (∃ m', AtomicSplitK.seqLaunch k s [p0, p1] s.mem = some m' ∧ m' "Other" 0 = s.mem "Other" 0) ∧
    AtomicSplitK.seqLaunch k s [p0, p1] s.mem = AtomicSplitK.seqLaunch k s [p1, p0] s.mem ∧
    own p0 ("C", 0) ∧ own p1 ("C", 0) ∧
    rd p0 ("A", 0) ∧ ¬ rd p1 ("A", 0) ∧ rd p1 ("A", 8) ∧ ¬ rd p0 ("A", 8) := by
  intro k s p0 p1 own rd
  obtain ⟨_, _, _, _, hPerm, hFrame, _⟩ := Row9Int4MatmulSplitK.int4_matmul_splitK_structural
    "A" "B" "C" "BS" "BZP" 4 4 16 16 1 4 1 4 1 4 1 1 1 4 2 2 8 2 2
    (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) ⟨1, rfl⟩
    (by omega) (Valid2DStrides.rowMajor 4 4) (by decide) (by decide) (by decide) (by decide)
    witnessState0
  have hOther : ∀ idx ∈ [p0, p1], ¬ own idx ("Other", 0) :=
    fun _ _ h => absurd h.1 (by decide)
  obtain ⟨hL, hO⟩ := hFrame [p0, p1] "Other" 0 hOther
  refine ⟨⟨_, hL, hO⟩, hPerm [p0, p1] [p1, p0] (List.Perm.swap p1 p0 []), ?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine ⟨rfl, ⟨0, by omega⟩, ⟨0, by omega⟩, ?_, ?_, ?_⟩ <;>
      simp [p0, splitIdx2_pid0, swizzleM1, swizzleN, cdiv]
  · refine ⟨rfl, ⟨0, by omega⟩, ⟨0, by omega⟩, ?_, ?_, ?_⟩ <;>
      simp [p1, splitIdx2_pid0, swizzleM1, swizzleN, cdiv]
  · refine Or.inl (Or.inl ⟨rfl, ⟨0, by omega⟩, 0, by omega, ?_, ?_⟩)
    · simp [p0, splitIdx2_pid1]
    · simp [p0, splitIdx2_pid0, swizzleM1, cdiv]
  · rintro ((⟨_, im, kc, _, hsl, ho⟩ | ⟨h, _⟩) | (⟨h, _⟩ | ⟨h, _⟩))
    · simp only [p1, splitIdx2_pid1] at hsl
      have : kc = 0 := by dsimp only at ho; omega
      subst this; simp at hsl
    all_goals exact absurd h (by decide)
  · refine Or.inl (Or.inl ⟨rfl, ⟨0, by omega⟩, 8, by omega, ?_, ?_⟩)
    · simp [p1, splitIdx2_pid1]
    · simp [p1, splitIdx2_pid0, swizzleM1, cdiv]
  · rintro ((⟨_, im, kc, _, hsl, ho⟩ | ⟨h, _⟩) | (⟨h, _⟩ | ⟨h, _⟩))
    · simp only [p0, splitIdx2_pid0, splitIdx2_pid1, swizzleM1, cdiv] at hsl ho
      have him := im.isLt
      have : kc = 8 := by omega
      subst this; simp at hsl
    all_goals exact absurd h (by decide)


#axiomsClean AtomicSplitK.atomicCell_comm
#axiomsClean AtomicSplitK.atomicUpdate_comm
#axiomsClean AtomicSplitK.writeMemTyped_atomic_mem
#axiomsClean AtomicSplitK.foldl_atomicAdd_real_unique
#axiomsClean AtomicSplitK.dot_finite
#axiomsClean AtomicSplitK.load_real_maskOther_finite
#axiomsClean AtomicSplitK.evalOp_add_dot_castReal_finite
#axiomsClean AtomicSplitK.slice_mod
#axiomsClean AtomicSplitK.seqLaunch_eq_foldl
#axiomsClean AtomicSplitK.seqLaunch_perm
#axiomsClean Row9Int4MatmulSplitK.int4_matmul_splitK_program
#axiomsClean Row9Int4MatmulSplitK.int4_matmul_splitK_foot_inBounds
#axiomsClean Row9Int4MatmulSplitK.int4_matmul_splitK_structural
#axiomsClean witness_int4_matmul_splitK

/--
info: Trust assumptions used by Row9Int4MatmulSplitK.int4_matmul_splitK_program:
  none
-/
#guard_msgs in
#print_trust_assumptions Row9Int4MatmulSplitK.int4_matmul_splitK_program

/--
info: Trust assumptions used by Row9Int4MatmulSplitK.int4_matmul_splitK_foot_inBounds:
  none
-/
#guard_msgs in
#print_trust_assumptions Row9Int4MatmulSplitK.int4_matmul_splitK_foot_inBounds

/--
info: Trust assumptions used by Row9Int4MatmulSplitK.int4_matmul_splitK_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions Row9Int4MatmulSplitK.int4_matmul_splitK_structural

/--
info: Trust assumptions used by witness_int4_matmul_splitK:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_int4_matmul_splitK

end
end VeriTile.Bench.Equiv.Examples.StructuralMatmul1
