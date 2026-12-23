import bench.equiv.examples.StructuralAttnLightning
import bench.equiv.examples.StructuralAttn4
import bench.tritonbench_g.mixed_sparse_attention.Kernels
import bench.tritonbench_g.triton_attention.Kernels

/-! # Cell-level structural Triton proofs for two multi-kernel attention rows (#2693, coordinator batch 8)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque: no theorem here says anything about the value that a
program stores. The final floating-point value waits for upstream.

`StructuralAttnMulti` (#2755) gives a region write frame for every kernel of
the rows `triton_attention`, `parallel_attention`,
`parallel_retention_attention` and `mixed_sparse_attention`. This file proves
the cell-level parts for the kernels below, on the quoted kernels lowered by
`ComputeKernel.toAlgKernel`:
1. a per-program write frame on an explicit cell footprint; masked lanes and
   boundary-checked rows are conjuncts of the footprint;
2. write-disjointness across the programs of one launch;
3. in-bounds writes below a bound implied by the launch grid and strides;
4. the whole-grid lift: every ordinary launch leaves cells outside all
   footprints unchanged, and successful programs give an ordinary launch whose
   frames declare exactly these footprints.

Covered: all four `mixed_sparse_attention` kernels (FP16 and BF16, source and
fused-mask), and the `triton_attention` kernels `_fwd_kernel` and
`_bwd_preprocess` (both copies). Not covered here: the `triton_attention`
kernel `_bwd_kernel` and the eight `parallel_attention` and
`parallel_retention_attention` kernels; they keep the region frame of
`StructuralAttnMulti` only.

The proofs reuse the frame triples (`HT`) and store lemmas of
`StructuralAttnLightning` (#2761), the grid bundle of `StructuralAttnChunk`
(#2756) and the nested-stride injectivity of `StructuralAttn4`.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttnCells

open VeriTile.Triton
open VeriTile.Bench.Equiv.Examples.StructuralAttnChunk
open VeriTile.Bench.Equiv.Examples.StructuralAttnLightning

set_option maxRecDepth 100000

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.bind bind

/-! ### Nested strides -/

/-- An offset `B * soh + row * sos + c * sod` with `B < HEAD`, `row < SEQLEN`,
`c < DIM` lies below `sob` under the nested stride premises. -/
theorem nest_lt {sob soh sos sod HEAD SEQLEN DIM B row c : Nat}
    (hsd : 0 < sod) (hds : DIM * sod ≤ sos) (hsh : SEQLEN * sos ≤ soh) (hhb : HEAD * soh ≤ sob)
    (hB : B < HEAD) (hrow : row < SEQLEN) (hc : c < DIM) : B * soh + row * sos + c * sod < sob := by
  have h1 : c * sod < sos := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc hsd) hds
  have h2 : row * sos + c * sod < soh :=
    calc row * sos + c * sod < row * sos + sos := by omega
      _ = (row + 1) * sos := by rw [Nat.succ_mul]
      _ ≤ SEQLEN * sos := Nat.mul_le_mul_right _ hrow
      _ ≤ soh := hsh
  calc B * soh + row * sos + c * sod = B * soh + (row * sos + c * sod) := by omega
    _ < B * soh + soh := by omega
    _ = (B + 1) * soh := by rw [Nat.succ_mul]
    _ ≤ HEAD * soh := Nat.mul_le_mul_right _ hB
    _ ≤ sob := hhb

/-- The same offset below `BS * sob` at batch `A < BS`. -/
theorem nest_bound {sob soh sos sod HEAD SEQLEN DIM BS A B row c : Nat}
    (hsd : 0 < sod) (hds : DIM * sod ≤ sos) (hsh : SEQLEN * sos ≤ soh) (hhb : HEAD * soh ≤ sob)
    (hA : A < BS) (hB : B < HEAD) (hrow : row < SEQLEN) (hc : c < DIM) :
    A * sob + B * soh + row * sos + c * sod < BS * sob := by
  have := nest_lt hsd hds hsh hhb hB hrow hc
  calc A * sob + B * soh + row * sos + c * sod = A * sob + (B * soh + row * sos + c * sod) := by
        omega
    _ < A * sob + sob := by omega
    _ = (A + 1) * sob := by rw [Nat.succ_mul]
    _ ≤ BS * sob := Nat.mul_le_mul_right _ hA

/-! ## Row `mixed_sparse_attention` -/

section MixedSparse

open VeriTile.Bench.Repairs.MixedSparseAttention.Whole002.TypedSource

/-- The natural number a program loads from cell `o` of `r`. -/
noncomputable def ldN (s : BlockState) (r : Region .nat) (o : Nat) : Nat :=
  s.readMemValue .nat (Region.cast r) o

/-- Output footprint of program `(m, hz)`: row `m * BLOCK_M + r` with
`r < BLOCK_M` below the loaded length `S` (the store mask `m_mask`), lane
`c < BLOCK_DMODEL`, at batch `hz // H` and head `hz % H`. The batch and head
offsets use `stride_qz` and `stride_qh`, as `qo_offset` in the source does. -/
def msFoot (Out : RegionName) (sqz sqh som sok BM BD H S m hz : Nat) : WriteFootprint :=
  fun a => a.1 = Out ∧ ∃ r c, r < BM ∧ c < BD ∧ m * BM + r < S ∧
    a.2 = hz / H * sqz + hz % H * sqh + (m * BM + r) * som + c * sok

/-- Address registers before `m_mask` is assigned. -/
def msInv0 (Out : RegionName) (sqz sqh som sok BM BD H S m hz : Nat) (s : BlockState) : Prop :=
  (∃ q : Tile .ptr [BM, BD], s.regs .ptr [BM, BD] "o_ptrs" = some q ∧ ∀ i, q.data i =
    (Out, hz / H * sqz + hz % H * sqh + (m * BM + i.1.val) * som + i.2.1.val * sok)) ∧
  (∃ v : Tile .nat [BM], s.regs .nat [BM] "offs_m" = some v ∧ ∀ i, v.data i = m * BM + i.1.val) ∧
  s.regs .nat [] "seqlen" = some (Tile.scalar S)

/-- Address registers and the store mask. -/
def msInv (Out : RegionName) (sqz sqh som sok BM BD H S m hz : Nat) (s : BlockState) : Prop :=
  msInv0 Out sqz sqh som sok BM BD H S m hz s ∧
  ∃ mk : Tile .bool [BM, 1], s.regs .bool [BM, 1] "m_mask" = some mk ∧
    ∀ i, mk.data i = Bool.true → m * BM + i.1.val < S

def msX : List RegName := ["o_ptrs", "offs_m", "seqlen", "m_mask"]

theorem msInv0_dep (Out : RegionName) (sqz sqh som sok BM BD H S m hz : Nat) :
    RegDep msX (msInv0 Out sqz sqh som sok BM BD H S m hz) := by
  rintro s t he ⟨⟨q, h1, h2⟩, ⟨v, h3, h4⟩, h5⟩
  refine ⟨⟨q, ?_, h2⟩, ⟨v, ?_, h4⟩, ?_⟩ <;> (rw [he _ (by simp [msX])]; assumption)

def msX0 : List RegName := ["o_ptrs", "offs_m", "seqlen"]

theorem msInv0_dep0 (Out : RegionName) (sqz sqh som sok BM BD H S m hz : Nat) :
    RegDep msX0 (msInv0 Out sqz sqh som sok BM BD H S m hz) := by
  rintro s t he ⟨⟨q, h1, h2⟩, ⟨v, h3, h4⟩, h5⟩
  refine ⟨⟨q, ?_, h2⟩, ⟨v, ?_, h4⟩, ?_⟩ <;> (rw [he _ (by simp [msX0])]; assumption)

theorem msInv_dep (Out : RegionName) (sqz sqh som sok BM BD H S m hz : Nat) :
    RegDep msX (msInv Out sqz sqh som sok BM BD H S m hz) := by
  rintro s t he ⟨h0, mk, h1, h2⟩
  exact ⟨msInv0_dep Out sqz sqh som sok BM BD H S m hz s t he h0, mk,
    by rw [he _ (by simp [msX])]; exact h1, h2⟩

set_option hygiene false in
/-- Shared frame proof of the four `mixed_sparse_attention` kernels. -/
macro "ms_frame_tac" : tactic => `(tactic| (
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v0, hv0, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v1, hv1, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v2, hv2, rfl⟩ := assign_inv hu
    have hu := single_run h
    obtain ⟨cv, -, ⟨-, h⟩ | ⟨-, rfl⟩⟩ := ifThen_inv hu
    swap
    · intro r o _
      simp [BlockState.withGridIndex]
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v3, hv3, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v4, -, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v5, hv5, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v6, hv6, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v7, -, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v8, -, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v9, -, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v10, -, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v11, hv11, rfl⟩ := assign_inv hu
    clear hu
    have hpid : ∀ ax, (st.withGridIndex idx).pids ax = idx.toPids ax := by
      intro ax; simp [BlockState.withGridIndex]
    simp [hpid] at hv0 hv1
    subst hv0 hv1
    by_cases hH : H = 0
    · simp [evalOp, hH] at hv2
    simp [evalOp, hH] at hv2 hv3 hv5 hv6
    subst hv2 hv3 hv5 hv6
    simp [evalOp, eval_ed0, eval_ed1] at hv11
    subst hv11
    clear * - h hH
    have hS : (st.withGridIndex idx).readMemValue TileDType.nat seqlens.cast (idx.toPids 1 / H) =
        ldN st seqlens (idx.toPids 1 / H) := rfl
    refine (fun hw => ?_) (HT_run (P := msFoot Out sqz sqh som sok BM BD H
        (ldN st seqlens (idx.toPids 1 / H)) (idx.toPids 0) (idx.toPids 1))
      (I := msInv0 Out sqz sqh som sok BM BD H (ldN st seqlens (idx.toPids 1 / H)) (idx.toPids 0) (idx.toPids 1))
      (J := msInv Out sqz sqh som sok BM BD H (ldN st seqlens (idx.toPids 1 / H)) (idx.toPids 0) (idx.toPids 1))
      ?_ _ _ ?_ h)
    · intro r o hno
      rw [← hw.2 r o hno]
      simp [BlockState.withGridIndex]
    · clear h
      repeat refine ht_keeps_cons (msInv0_dep _ _ _ _ _ _ _ _ _ _ _) rfl ?_
      refine ht_cons (J := msInv Out sqz sqh som sok BM BD H (ldN st seqlens (idx.toPids 1 / H))
        (idx.toPids 0) (idx.toPids 1)) (hs_assign ?_) ?_
      · intro s v h0 hv
        have ⟨_, ⟨om, hom, homd⟩, hsl⟩ := h0
        simp [eval_ed1, hom, hsl] at hv
        subst hv
        refine ⟨regDep_setReg (msInv0_dep0 _ _ _ _ _ _ _ _ _ _ _) rfl s _ _ _ h0, _,
          BlockState.setReg_same _ _ _ _ _, fun i hi => ?_⟩
        simp [ComparableDType.lt, homd] at hi
        exact hi
      repeat refine ht_keeps_cons (msInv_dep _ _ _ _ _ _ _ _ _ _ _) rfl ?_
      refine ht_single (hs_store_ref (regDep_regs (msInv_dep _ _ _ _ _ _ _ _ _ _ _)) ?_)
      rintro s ⟨⟨⟨q0, hq, hqd⟩, -, -⟩, mk, hmk, hmkd⟩ q hq' act ha i hi
      rw [hq] at hq'
      cases hq'
      simp [storeActive, evalOp, hmk] at ha
      subst ha
      simp [Tile.remap] at hi
      rw [hqd]
      exact ⟨rfl, i.1, i.2.1, i.1.isLt, i.2.1.isLt, hmkd _ hi, rfl⟩
    · refine ⟨⟨_, by simp; exact rfl, fun i => ?_⟩, ⟨_, by simp; exact rfl, fun i => ?_⟩, by simp [hS]⟩
      · simp [NumericDType.add, NumericDType.mul, IntegralDType.floorDiv, IntegralDType.mod]
        rfl
      · simp [NumericDType.add, NumericDType.mul]
  ))

/-- The four quoted `mixed_sparse_attention` kernels: FP16 and BF16 storage,
each as the source kernel and as the kernel with the fused `tl.where` mask. -/
inductive MsVariant where
  | fp16Source | fp16Fused | bf16Source | bf16Fused

/-- The quoted kernel of variant `v`. -/
noncomputable def msKernel (v : MsVariant) (Q K V : RegionName) (seqlens : Region .nat) (sm_scale : ℝ)
    (block_count block_offset column_count column_index : Region .nat) (Out : RegionName)
    (sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD : Nat) : ComputeKernel :=
  match v with
  | .fp16Source => FP16.sourceKernel Q K V seqlens sm_scale block_count block_offset column_count
      column_index Out sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD
  | .fp16Fused => FP16.fusedMaskKernel Q K V seqlens sm_scale block_count block_offset column_count
      column_index Out sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD
  | .bf16Source => BF16.sourceKernel Q K V seqlens sm_scale block_count block_offset column_count
      column_index Out sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD
  | .bf16Fused => BF16.fusedMaskKernel Q K V seqlens sm_scale block_count block_offset column_count
      column_index Out sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD

/-- Row `mixed_sparse_attention`, every kernel: a successful run of program
`(m, hz)` changes memory only inside `msFoot`, with the loaded length
`seqlens[hz // H]`. The early `return` and both block loops are covered; the
loops load only. Structural only; no floating-point value is claimed. -/
theorem ms_frame (v : MsVariant) (Q K V : RegionName) (seqlens : Region .nat) (sm_scale : ℝ)
    (block_count block_offset column_count column_index : Region .nat) (Out : RegionName)
    (sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD : Nat) {G0 G1 : Nat}
    (idx : GridIndex (grid2D G0 G1)) (st t : BlockState)
    (h : exec (msKernel v Q K V seqlens sm_scale block_count block_offset column_count
      column_index Out sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ msFoot Out sqz sqh som sok BM BD H (ldN st seqlens (idx.toPids 1 / H))
      (idx.toPids 0) (idx.toPids 1) (r, o) → t.mem r o = st.mem r o := by
  cases v <;>
  unfold exec at h <;>
  simp only [msKernel, FP16.sourceKernel, FP16.fusedMaskKernel, BF16.sourceKernel,
    BF16.fusedMaskKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind] at h <;>
  ms_frame_tac

theorem msFoot_disjoint {Out : RegionName} {sqz sqh som sok BM BD H N Z G0 G1 : Nat} (Sf : Nat → Nat)
    (hH : 0 < H) (hG1 : G1 ≤ Z * H) (hsok : 0 < sok) (hBD : BD * sok ≤ som) (hN : N * som ≤ sqh)
    (hHq : H * sqh ≤ sqz) (hS : ∀ z < Z, Sf z ≤ N) (i j : GridIndex (grid2D G0 G1)) (hij : i ≠ j)
    (a : MemCellAddr) :
    msFoot Out sqz sqh som sok BM BD H (Sf (i.toPids 1 / H)) (i.toPids 0) (i.toPids 1) a →
    msFoot Out sqz sqh som sok BM BD H (Sf (j.toPids 1 / H)) (j.toPids 0) (j.toPids 1) a → False := by
  rintro ⟨-, r, c, hr, hc, hrow, he⟩ ⟨-, r', c', hr', hc', hrow', he'⟩
  have hz : ∀ x : GridIndex (grid2D G0 G1), x.toPids 1 / H < Z := fun x =>
    (Nat.div_lt_iff_lt_mul hH).mpr (lt_of_lt_of_le (grid2D_pid1_lt x) hG1)
  obtain ⟨eA, eB, erow⟩ := VeriTile.Bench.Equiv.Examples.StructuralAttn4.fa_O_inj hsok hBD hN hHq
    (Nat.mod_lt _ hH) (lt_of_lt_of_le hrow (hS _ (hz i))) hc
    (Nat.mod_lt _ hH) (lt_of_lt_of_le hrow' (hS _ (hz j))) hc' (he.symm.trans he')
  refine hij (grid2D_ext (mr_inj hr hr' erow).1 ?_)
  rw [← Nat.div_add_mod (i.toPids 1) H, ← Nat.div_add_mod (j.toPids 1) H, eA, eB]

theorem msFoot_inBounds {Out : RegionName} {sqz sqh som sok BM BD H N Z G0 G1 : Nat} (Sf : Nat → Nat)
    (hH : 0 < H) (hG1 : G1 ≤ Z * H) (hsok : 0 < sok) (hBD : BD * sok ≤ som) (hN : N * som ≤ sqh)
    (hHq : H * sqh ≤ sqz) (hS : ∀ z < Z, Sf z ≤ N) (idx : GridIndex (grid2D G0 G1)) (a : MemCellAddr)
    (ha : msFoot Out sqz sqh som sok BM BD H (Sf (idx.toPids 1 / H)) (idx.toPids 0) (idx.toPids 1) a) :
    a.1 = Out ∧ a.2 < Z * sqz := by
  obtain ⟨h1, r, c, hr, hc, hrow, he⟩ := ha
  have hz : idx.toPids 1 / H < Z :=
    (Nat.div_lt_iff_lt_mul hH).mpr (lt_of_lt_of_le (grid2D_pid1_lt idx) hG1)
  exact ⟨h1, he ▸ nest_bound hsok hBD hN hHq hz (Nat.mod_lt _ hH)
    (lt_of_lt_of_le hrow (hS _ hz)) hc⟩

/-- Row `mixed_sparse_attention`, every kernel, on grid `(G0, G1)` with
`G1 ≤ Z * H`: write-disjointness across programs, the whole-grid lift, and
in-bounds writes below `Z * stride_qz`. The store mask `offs_m < seqlen` is
the row conjunct of `msFoot`. Premises: `0 < H`; every loaded length
`seqlens[z]` with `z < Z` is at most `N_CTX`; the nested output strides
`0 < stride_ok`, `BLOCK_DMODEL * stride_ok ≤ stride_om`,
`N_CTX * stride_om ≤ stride_qh` and `H * stride_qh ≤ stride_qz` (the source
offsets the output by the query strides `stride_qz` and `stride_qh`; the
premises hold with equality for contiguous `Q` and `Out` of the same shape).
Structural only; FP value waits for upstream. -/
theorem mixed_sparse_attention_structural (v : MsVariant) (Q K V : RegionName) (seqlens : Region .nat)
    (sm_scale : ℝ) (block_count block_offset column_count column_index : Region .nat)
    (Out : RegionName)
    (sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD G0 G1 : Nat) (st : BlockState)
    (hH : 0 < H) (hG1 : G1 ≤ Z * H) (hsok : 0 < sok) (hBD : BD * sok ≤ som)
    (hN : N_CTX * som ≤ sqh) (hHq : H * sqh ≤ sqz) (hS : ∀ z < Z, ldN st seqlens z ≤ N_CTX) :
    GridStructural (msKernel v Q K V seqlens sm_scale block_count block_offset column_count
        column_index Out sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
        Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD).toAlgKernel (grid2D G0 G1)
        (fun idx => msFoot Out sqz sqh som sok BM BD H (ldN st seqlens (idx.toPids 1 / H))
          (idx.toPids 0) (idx.toPids 1)) st ∧
      (∀ (idx : GridIndex (grid2D G0 G1)) a, msFoot Out sqz sqh som sok BM BD H
        (ldN st seqlens (idx.toPids 1 / H)) (idx.toPids 0) (idx.toPids 1) a →
        a.1 = Out ∧ a.2 < Z * sqz) :=
  ⟨gridStructural_of (fun idx t h => ms_frame v Q K V seqlens sm_scale block_count block_offset
      column_count column_index Out sqz sqh sqm sqk skz skh skn skk svz svh svn svk soz soh som sok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BM BN BD idx st t h)
    (msFoot_disjoint (ldN st seqlens) hH hG1 hsok hBD hN hHq hS),
    msFoot_inBounds (ldN st seqlens) hH hG1 hsok hBD hN hHq hS⟩

/-- A state whose `seqlens` cells all hold `3`. -/
def msW : BlockState where
  mem := fun r _ => if r = "seqlens" then MemCell.of .nat 3 else MemCell.real 0
  regs := fun _ _ _ => none
  pids := fun _ => 0

theorem msW_len (z : Nat) : ldN msW ⟨"seqlens"⟩ z = 3 := rfl

/-- `Z = 1`, `H = 2`, `N_CTX = 4`, `BLOCK_M = BLOCK_DMODEL = 2`, contiguous
strides `(16, 8, 2, 1)`, every loaded length `3`: the premises hold; program
`(1, 1)` owns cell `12` (row 2), program `(1, 0)` does not, and the masked
row 3 (cell `14`) is owned by neither. -/
theorem witness_mixed_sparse :
    (0 < 2 ∧ 2 ≤ 1 * 2 ∧ 0 < 1 ∧ 2 * 1 ≤ 2 ∧ 4 * 2 ≤ 8 ∧ 2 * 8 ≤ 16 ∧
      ∀ z < 1, ldN msW ⟨"seqlens"⟩ z ≤ 4) ∧
    msFoot "Out" 16 8 2 1 2 2 2 (ldN msW ⟨"seqlens"⟩ (1 / 2)) 1 1 ("Out", 12) ∧
    ¬ msFoot "Out" 16 8 2 1 2 2 2 (ldN msW ⟨"seqlens"⟩ (0 / 2)) 1 0 ("Out", 12) ∧
    ¬ msFoot "Out" 16 8 2 1 2 2 2 (ldN msW ⟨"seqlens"⟩ (1 / 2)) 1 1 ("Out", 14) := by
  simp only [msW_len]
  refine ⟨⟨by decide, by decide, by decide, by decide, by decide, by decide, fun z _ => by decide⟩,
    ⟨rfl, 0, 0, by decide, by decide, by decide, by decide⟩, ?_, ?_⟩
  · rintro ⟨-, r, c, hr, hc, hrow, he⟩
    change 12 = 0 / 2 * 16 + 0 % 2 * 8 + (1 * 2 + r) * 2 + c * 1 at he
    omega
  · rintro ⟨-, r, c, hr, hc, hrow, he⟩
    change 14 = 1 / 2 * 16 + 1 % 2 * 8 + (1 * 2 + r) * 2 + c * 1 at he
    change 1 * 2 + r < 3 at hrow
    omega

end MixedSparse

/-! ## Row `triton_attention` -/

section TritonAttention

open VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source

/-- Footprint of preprocess program `x`: rows `x * BLOCK_M + r` with
`r < BLOCK_M` of `NewDO` (row width `D_HEAD`) and of `Delta`. The stores are
unmasked. -/
def ppFoot (NewDO Delta : RegionName) (BM BD x : Nat) : WriteFootprint :=
  fun a => (a.1 = NewDO ∧ ∃ r c, r < BM ∧ c < BD ∧ a.2 = (x * BM + r) * BD + c) ∨
    (a.1 = Delta ∧ ∃ r, r < BM ∧ a.2 = x * BM + r)

set_option hygiene false in
/-- Shared frame proof of the two preprocess kernels. -/
macro "pp_frame_tac" : tactic => `(tactic| (
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v0, hv0, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨v1, hv1, rfl⟩ := assign_inv hu
    iterate 8
      obtain ⟨_, hu, h⟩ := cons_inv h
      obtain ⟨_, -, rfl⟩ := assign_inv hu
    obtain ⟨u, hu, h⟩ := cons_inv h
    have hl := single_run h
    clear h
    have hpid : ∀ ax, (st.withGridIndex idx).pids ax = idx.toPids ax := by
      intro ax; simp [BlockState.withGridIndex]
    simp [hpid] at hv0 hv1
    try simp [evalOp, Nat.shiftLeft_eq] at hv0
    subst hv0 hv1
    obtain ⟨offs, act, hp, ha, hw1⟩ := store_region_writeWithin _ _ _ _ hu
    have hr1 := VeriTile.Bench.Equiv.Examples.StructuralAttn4.store_region_regs _ _ _ _ hu
    obtain ⟨offs2, act2, hp2, ha2, hw2⟩ := store_region_writeWithin _ _ _ _ hl
    simp [evalOp, eval_ed0, eval_ed1, BlockState.setReg] at hp
    simp only [evalOp, hr1] at hp2
    simp [BlockState.setReg] at hp2
    simp [storeActive] at ha ha2
    subst hp hp2 ha ha2
    intro r o hno
    rw [← hw2 r o ?_, ← hw1 r o ?_]
    · simp [BlockState.withGridIndex]
    · rintro ⟨i, -, he⟩
      apply hno
      simp [NumericDType.add, NumericDType.mul] at he
      obtain ⟨rfl, rfl⟩ := he
      exact Or.inl ⟨rfl, i.1, i.2.1, i.1.isLt, i.2.1.isLt, rfl⟩
    · rintro ⟨i, -, he⟩
      apply hno
      simp [NumericDType.add, NumericDType.mul] at he
      obtain ⟨rfl, rfl⟩ := he
      exact Or.inr ⟨rfl, i.1, i.1.isLt, rfl⟩
  ))

/-- Row `triton_attention`, kernel `_bwd_preprocess`: a successful run of
program `x` changes memory only inside `ppFoot`. Structural only; no
floating-point value is claimed. -/
theorem pp_frame (dt odt : FloatDType) (Out DO L NewDO Delta : RegionName) (BM BD : Nat) {G : Nat}
    (idx : GridIndex (grid1D G)) (st t : BlockState)
    (h : exec (preprocessTypedKernel dt odt Out DO L NewDO Delta BM BD).toAlgKernel
      (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ ppFoot NewDO Delta BM BD (idx.toPids 0) (r, o) → t.mem r o = st.mem r o := by
  unfold exec at h
  simp only [preprocessTypedKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind] at h
  pp_frame_tac

/-- Row `triton_attention`, kernel `_bwd_preprocess` with `BLOCK_M = 128`
(the shifted copy, `off_m = (pid << 7) + arange(128)`): a successful run of
program `x` changes memory only inside `ppFoot … 128 D_HEAD x`. Structural
only; no floating-point value is claimed. -/
theorem pp_shifted_frame (dt odt : FloatDType) (Out DO L NewDO Delta : RegionName) (BD : Nat) {G : Nat}
    (idx : GridIndex (grid1D G)) (st t : BlockState)
    (h : exec (preprocessShiftedTypedKernel dt odt Out DO L NewDO Delta BD).toAlgKernel
      (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ ppFoot NewDO Delta 128 BD (idx.toPids 0) (r, o) → t.mem r o = st.mem r o := by
  unfold exec at h
  simp only [preprocessShiftedTypedKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind] at h
  pp_frame_tac

/-- Footprint of forward program `(x, hz)`: cells `hz * N_CTX + x * BLOCK_M + r`
with `r < BLOCK_M` of `L` and `M` (unmasked stores), and the checked tile of
`out_tile_ptr`: rows `hz * q2 + x * BLOCK_M + r` below `D0` and lanes
`c < BLOCK_DMODEL` of `Out`, where `q2 = stride_qh // stride_qm // stride_qk`. -/
def fwFoot (L M Out : RegionName) (N som son D0 BM BD q2 x hz : Nat) : WriteFootprint :=
  fun a => ((a.1 = L ∨ a.1 = M) ∧ ∃ r, r < BM ∧ a.2 = hz * N + (x * BM + r)) ∨
    tileFoot Out 0 D0 BD BM BD som son (hz * q2 + x * BM) 0 a

def fwX : List RegName := ["out_tile_ptr", "off_hz"]

/-- Row `triton_attention`, kernel `_fwd_kernel`: a successful run of program
`(x, hz)` changes memory only inside `fwFoot`. The key/value loop loads only.
Structural only; no floating-point value is claimed. -/
theorem fw_frame (dt odt : FloatDType) (Q K V L M Out : RegionName) (sm_scale : ℝ)
    (sqz sqh sqm sqk skz skh skn skk svz svh svk svn soz soh som son
      Z H N_CTX D0 BM BD BN : Nat) {G0 G1 : Nat}
    (idx : GridIndex (grid2D G0 G1)) (st t : BlockState)
    (h : exec (forwardTypedKernel dt odt Q K V L M Out sm_scale sqz sqh sqm sqk skz skh skn skk
      svz svh svk svn soz soh som son Z H N_CTX D0 BM BD BN).toAlgKernel
      (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ fwFoot L M Out N_CTX som son D0 BM BD (sqh / sqm / sqk) (idx.toPids 0) (idx.toPids 1)
      (r, o) → t.mem r o = st.mem r o := by
  unfold exec at h
  simp only [forwardTypedKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind] at h
  have hpid : ∀ ax, (st.withGridIndex idx).pids ax = idx.toPids ax := by
    intro ax; simp [BlockState.withGridIndex]
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v0, hv0, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v1, hv1, rfl⟩ := assign_inv hu
  iterate 5
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨_, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v7, hv7, rfl⟩ := assign_inv hu
  iterate 3
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨_, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v11, hv11, rfl⟩ := assign_inv hu
  obtain ⟨u1, hq, h1⟩ := cons_inv h
  obtain ⟨u2, hlp, h⟩ := cons_inv h1
  clear * - h hq hlp hv0 hv1 hv7 hv11 hpid
  have k1 := keeps_stmt fwX _ _ _ rfl hq
  have k2 := keeps_stmt fwX _ _ _ rfl hlp
  simp [hpid] at hv0 hv1
  subst hv0 hv1
  simp [evalOp] at hv7
  subst hv7
  simp [evalOp] at hv11
  subst hv11
  have hp2 : u2.pids = (st.withGridIndex idx).pids := k2.2.1.trans k1.2.1
  have hoff : u2.regs .nat [] "off_hz" = some (Tile.scalar (idx.toPids 1)) :=
    (k2.2.2.2.2 "off_hz" (by simp [fwX]) _ _).trans ((k1.2.2.2.2 "off_hz" (by simp [fwX]) _ _).trans
      (by simp))
  have hout : u2.regs .blockPtr [BM, BD] "out_tile_ptr" = some (bpTile Out 0 D0 BD BM BD som son
      (idx.toPids 1 * (sqh / sqm / sqk) + idx.toPids 0 * BM) 0) :=
    (k2.2.2.2.2 "out_tile_ptr" (by simp [fwX]) _ _).trans
      ((k1.2.2.2.2 "out_tile_ptr" (by simp [fwX]) _ _).trans (by simp; rfl))
  have hmem : ∀ r o, u2.mem r o = st.mem r o := fun r o => by
    rw [k2.1, k1.1]; simp [BlockState.withGridIndex]
  clear k1 k2 hq hlp
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w0, hw0, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w1, hw1, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w2, hw2, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w3, hw3, rfl⟩ := assign_inv hu
  obtain ⟨u5, hsL, h⟩ := cons_inv h
  obtain ⟨u6, hsM, h⟩ := cons_inv h
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w4, -, rfl⟩ := assign_inv hu
  have hsO := single_run h
  clear h hu
  simp [hp2, hpid] at hw0
  subst hw0
  simp at hw1
  subst hw1
  simp [evalOp, hoff] at hw2 hw3
  subst hw2 hw3
  have rL := store_ptr_regs _ _ _ hsL
  have rM := store_ptr_regs _ _ _ hsM
  obtain ⟨pL, aL, hpL, haL, hwL⟩ := store_ptr_writeWithin _ _ _ hsL
  obtain ⟨pM, aM, hpM, haM, hwM⟩ := store_ptr_writeWithin _ _ _ hsM
  simp only [evalOp, rL] at hpM
  simp [BlockState.setReg] at hpL hpM
  have hO := (bp_store "out_tile_ptr" _
    ((BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)).trans (by
      rw [rM, rL]; simpa [BlockState.setReg] using hout)) hsO).2
  simp [storeActive] at haL haM
  subst hpL hpM haL haM
  intro r o hno
  rw [← hO r o (fun h => hno (Or.inr h)), BlockState.setReg_mem, ← hwM r o ?_, ← hwL r o ?_]
  · simp [hmem]
  · rintro ⟨i, -, he⟩
    apply hno
    simp [Tile.ptrAdd, NumericDType.add, NumericDType.mul] at he
    obtain ⟨rfl, rfl⟩ := he
    exact Or.inl ⟨Or.inl rfl, i.1, i.1.isLt, rfl⟩
  · rintro ⟨i, -, he⟩
    apply hno
    simp [Tile.ptrAdd, NumericDType.add, NumericDType.mul] at he
    obtain ⟨rfl, rfl⟩ := he
    exact Or.inl ⟨Or.inr rfl, i.1, i.1.isLt, rfl⟩

/-! ### Footprint facts and structural theorems -/

theorem ppFoot_disjoint {NewDO Delta : RegionName} (hND : NewDO ≠ Delta) {BM BD G : Nat}
    (i j : GridIndex (grid1D G)) (hij : i ≠ j) (a : MemCellAddr) :
    ppFoot NewDO Delta BM BD (i.toPids 0) a → ppFoot NewDO Delta BM BD (j.toPids 0) a → False := by
  rintro (⟨h1, r, c, hr, hc, he⟩ | ⟨h1, r, hr, he⟩) (⟨h2, r', c', hr', hc', he'⟩ | ⟨h2, r', hr', he'⟩)
  · obtain ⟨e, -⟩ := mr_inj hc hc' (he.symm.trans he')
    exact hij (grid1D_ext (mr_inj hr hr' e).1)
  · exact hND (h1.symm.trans h2)
  · exact hND (h2.symm.trans h1)
  · exact hij (grid1D_ext (mr_inj hr hr' (he.symm.trans he')).1)

theorem ppFoot_inBounds {NewDO Delta : RegionName} {BM BD G : Nat} (idx : GridIndex (grid1D G))
    (a : MemCellAddr) (ha : ppFoot NewDO Delta BM BD (idx.toPids 0) a) :
    (a.1 = NewDO ∧ a.2 < G * BM * BD) ∨ (a.1 = Delta ∧ a.2 < G * BM) := by
  rcases ha with ⟨h1, r, c, hr, hc, he⟩ | ⟨h1, r, hr, he⟩
  · exact Or.inl ⟨h1, he ▸ rc_lt (row_lt (grid1D_pid_lt idx) hr le_rfl) hc⟩
  · exact Or.inr ⟨h1, he ▸ row_lt (grid1D_pid_lt idx) hr le_rfl⟩

/-- Row `triton_attention`, kernel `_bwd_preprocess` on grid `G`:
write-disjointness across programs, the whole-grid lift, and in-bounds writes
below `G * BLOCK_M * D_HEAD` (`NewDO`) and `G * BLOCK_M` (`Delta`). Premise:
`NewDO ≠ Delta` (distinct host allocations). The stores are unmasked; the
bounds come from the grid. Structural only; FP value waits for upstream. -/
theorem triton_attention_preprocess_structural (dt odt : FloatDType) (Out DO L NewDO Delta : RegionName)
    (BM BD G : Nat) (hND : NewDO ≠ Delta) (st : BlockState) :
    GridStructural (preprocessTypedKernel dt odt Out DO L NewDO Delta BM BD).toAlgKernel (grid1D G)
        (fun idx => ppFoot NewDO Delta BM BD (idx.toPids 0)) st ∧
      (∀ (idx : GridIndex (grid1D G)) a, ppFoot NewDO Delta BM BD (idx.toPids 0) a →
        (a.1 = NewDO ∧ a.2 < G * BM * BD) ∨ (a.1 = Delta ∧ a.2 < G * BM)) :=
  ⟨gridStructural_of (fun idx t h => pp_frame dt odt Out DO L NewDO Delta BM BD idx st t h)
    (ppFoot_disjoint hND), ppFoot_inBounds⟩

/-- Row `triton_attention`, kernel `_bwd_preprocess` with `BLOCK_M = 128` (the
shifted copy): the same conclusions as
`triton_attention_preprocess_structural` with `BLOCK_M = 128`. Structural only;
FP value waits for upstream. -/
theorem triton_attention_preprocess_shifted_structural (dt odt : FloatDType)
    (Out DO L NewDO Delta : RegionName) (BD G : Nat) (hND : NewDO ≠ Delta) (st : BlockState) :
    GridStructural (preprocessShiftedTypedKernel dt odt Out DO L NewDO Delta BD).toAlgKernel (grid1D G)
        (fun idx => ppFoot NewDO Delta 128 BD (idx.toPids 0)) st ∧
      (∀ (idx : GridIndex (grid1D G)) a, ppFoot NewDO Delta 128 BD (idx.toPids 0) a →
        (a.1 = NewDO ∧ a.2 < G * 128 * BD) ∨ (a.1 = Delta ∧ a.2 < G * 128)) :=
  ⟨gridStructural_of (fun idx t h => pp_shifted_frame dt odt Out DO L NewDO Delta BD idx st t h)
    (ppFoot_disjoint hND), ppFoot_inBounds⟩

theorem fwFoot_disjoint {L M Out : RegionName} (hLO : L ≠ Out) (hMO : M ≠ Out)
    {N som son D0 BM BD q2 G0 G1 : Nat} (hG0 : G0 * BM ≤ N) (hq : G0 * BM ≤ q2) (hson : 0 < son)
    (hBD : BD * son ≤ som) (i j : GridIndex (grid2D G0 G1)) (hij : i ≠ j) (a : MemCellAddr) :
    fwFoot L M Out N som son D0 BM BD q2 (i.toPids 0) (i.toPids 1) a →
    fwFoot L M Out N som son D0 BM BD q2 (j.toPids 0) (j.toPids 1) a → False := by
  have hc : ∀ c, c < BD → c * son < som := fun c h =>
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right h hson) hBD
  rintro (⟨h1, r, hr, he⟩ | ⟨h1, r, c, hr, hcc, -, -, he⟩)
    (⟨h2, r', hr', he'⟩ | ⟨h2, r', c', hr', hcc', -, -, he'⟩)
  · obtain ⟨e1, e2⟩ := mr_inj (row_lt (grid2D_pid0_lt i) hr hG0) (row_lt (grid2D_pid0_lt j) hr' hG0)
      (he.symm.trans he')
    exact hij (grid2D_ext (mr_inj hr hr' e2).1 e1)
  · rcases h1 with h1 | h1
    · exact hLO (h1.symm.trans h2)
    · exact hMO (h1.symm.trans h2)
  · rcases h2 with h2 | h2
    · exact hLO (h2.symm.trans h1)
    · exact hMO (h2.symm.trans h1)
  · have e : (i.toPids 1 * q2 + i.toPids 0 * BM + r) * som + c * son =
        (j.toPids 1 * q2 + j.toPids 0 * BM + r') * som + c' * son := by
      have := he.symm.trans he'
      simpa using this
    obtain ⟨e1, -⟩ := mr_inj (hc _ (by simpa using hcc)) (hc _ (by simpa using hcc')) e
    have e1' : i.toPids 1 * q2 + (i.toPids 0 * BM + r) = j.toPids 1 * q2 + (j.toPids 0 * BM + r') := by
      simpa [Nat.add_assoc] using e1
    obtain ⟨e2, e3⟩ := mr_inj (row_lt (grid2D_pid0_lt i) hr hq) (row_lt (grid2D_pid0_lt j) hr' hq) e1'
    exact hij (grid2D_ext (mr_inj hr hr' e3).1 e2)

theorem fwFoot_inBounds {L M Out : RegionName} {N som son D0 BM BD q2 G0 G1 : Nat} (hG0 : G0 * BM ≤ N)
    (hson : 0 < son) (hBD : BD * son ≤ som) (idx : GridIndex (grid2D G0 G1)) (a : MemCellAddr)
    (ha : fwFoot L M Out N som son D0 BM BD q2 (idx.toPids 0) (idx.toPids 1) a) :
    ((a.1 = L ∨ a.1 = M) ∧ a.2 < G1 * N) ∨ (a.1 = Out ∧ a.2 < D0 * som) := by
  rcases ha with ⟨h1, r, hr, he⟩ | ⟨h1, r, c, hr, hcc, hrow, -, he⟩
  · exact Or.inl ⟨h1, he ▸ row_lt (grid2D_pid1_lt idx) (row_lt (grid2D_pid0_lt idx) hr hG0) le_rfl⟩
  · refine Or.inr ⟨h1, ?_⟩
    have hc : c * son < som := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (by simpa using hcc) hson) hBD
    rw [he]
    have := row_lt (B := som) hrow hc le_rfl
    simpa using this

/-- Row `triton_attention`, kernel `_fwd_kernel` on grid `(G0, G1)`:
write-disjointness across programs, the whole-grid lift, and in-bounds writes
below `G1 * N_CTX` (`L`, `M`) and `D0 * stride_om` (`Out`). The `Out` store's
`boundary_check=(0, 1)` is the row conjunct `hz * q2 + x * BLOCK_M + r < D0`
of `fwFoot`, with `q2 = stride_qh // stride_qm // stride_qk`. Premises: `L`
and `M` are distinct from `Out` (`L` and `M` take the same offsets, so they
need not differ from each other); `G0 * BLOCK_M ≤ N_CTX` and `G0 * BLOCK_M ≤ q2`
(each head's query blocks fit in one row of `L`, `M` and in one head of `Out`;
the `L` and `M` stores are unmasked); `0 < stride_on` and
`BLOCK_DMODEL * stride_on ≤ stride_om`. Structural only; FP value waits for
upstream. -/
theorem triton_attention_fwd_structural (dt odt : FloatDType) (Q K V L M Out : RegionName) (sm_scale : ℝ)
    (sqz sqh sqm sqk skz skh skn skk svz svh svk svn soz soh som son
      Z H N_CTX D0 BM BD BN G0 G1 : Nat) (st : BlockState)
    (hLO : L ≠ Out) (hMO : M ≠ Out) (hG0 : G0 * BM ≤ N_CTX)
    (hq : G0 * BM ≤ sqh / sqm / sqk) (hson : 0 < son) (hBD : BD * son ≤ som) :
    GridStructural (forwardTypedKernel dt odt Q K V L M Out sm_scale sqz sqh sqm sqk skz skh skn skk
        svz svh svk svn soz soh som son Z H N_CTX D0 BM BD BN).toAlgKernel (grid2D G0 G1)
        (fun idx => fwFoot L M Out N_CTX som son D0 BM BD (sqh / sqm / sqk) (idx.toPids 0)
          (idx.toPids 1)) st ∧
      (∀ (idx : GridIndex (grid2D G0 G1)) a,
        fwFoot L M Out N_CTX som son D0 BM BD (sqh / sqm / sqk) (idx.toPids 0) (idx.toPids 1) a →
        ((a.1 = L ∨ a.1 = M) ∧ a.2 < G1 * N_CTX) ∨ (a.1 = Out ∧ a.2 < D0 * som)) :=
  ⟨gridStructural_of (fun idx t h => fw_frame dt odt Q K V L M Out sm_scale sqz sqh sqm sqk skz skh
      skn skk svz svh svk svn soz soh som son Z H N_CTX D0 BM BD BN idx st t h)
    (fwFoot_disjoint hLO hMO hG0 hq hson hBD), fwFoot_inBounds hG0 hson hBD⟩

/-! ### Premise and footprint witnesses

Concrete parameters satisfy every premise above, each footprint is not empty
(a named program owns a named cell that its neighbour does not), and a masked
row is excluded. These witnesses do not show that a program runs; the frame
theorems hold for every successful run. -/

/-- Preprocess with `BLOCK_M = D_HEAD = 2`: program `1` owns `NewDO[4]` and
`Delta[2]`, program `0` owns neither. -/
theorem witness_preprocess :
    ("NewDO" ≠ "Delta") ∧
    ppFoot "NewDO" "Delta" 2 2 1 ("NewDO", 4) ∧ ¬ ppFoot "NewDO" "Delta" 2 2 0 ("NewDO", 4) ∧
    ppFoot "NewDO" "Delta" 2 2 1 ("Delta", 2) ∧ ¬ ppFoot "NewDO" "Delta" 2 2 0 ("Delta", 2) := by
  refine ⟨by decide, Or.inl ⟨rfl, 0, 0, by decide, by decide, rfl⟩, ?_,
    Or.inr ⟨rfl, 0, by decide, rfl⟩, ?_⟩
  · rintro (⟨-, r, c, hr, hc, he⟩ | ⟨h, -⟩)
    · change 4 = (0 * 2 + r) * 2 + c at he
      omega
    · exact absurd h (by decide)
  · rintro (⟨h, -⟩ | ⟨-, r, hr, he⟩)
    · exact absurd h (by decide)
    · change 2 = 0 * 2 + r at he
      omega

/-- Forward with `N_CTX = 4`, `D0 = 3`, `BLOCK_M = BLOCK_DMODEL = 2`,
`q2 = 4`, strides `(2, 1)` on a `(2, 1)` grid: the premises hold; program
`(1, 0)` owns `L[2]` and `Out[4]` (row 2), program `(0, 0)` does not own
`L[2]`, and row 3 (`Out[6]`) fails the boundary check `row < D0`. -/
theorem witness_fwd :
    ("L" ≠ "Out" ∧ "M" ≠ "Out" ∧ 2 * 2 ≤ 4 ∧ 2 * 2 ≤ 4 ∧ 0 < 1 ∧ 2 * 1 ≤ 2) ∧
    fwFoot "L" "M" "Out" 4 2 1 3 2 2 4 1 0 ("L", 2) ∧
    ¬ fwFoot "L" "M" "Out" 4 2 1 3 2 2 4 0 0 ("L", 2) ∧
    fwFoot "L" "M" "Out" 4 2 1 3 2 2 4 1 0 ("Out", 4) ∧
    ¬ fwFoot "L" "M" "Out" 4 2 1 3 2 2 4 1 0 ("Out", 6) := by
  refine ⟨by decide, Or.inl ⟨Or.inl rfl, 0, by decide, rfl⟩, ?_,
    Or.inr ⟨rfl, 0, 0, by decide, by decide, by decide, by decide, rfl⟩, ?_⟩
  · rintro (⟨-, r, hr, he⟩ | ⟨h, -⟩)
    · change 2 = 0 * 4 + (0 * 2 + r) at he
      omega
    · exact absurd h (by decide)
  · rintro (⟨h | h, -⟩ | ⟨-, r, c, hr, hc, hrow, -, he⟩)
    · exact absurd h (by decide)
    · exact absurd h (by decide)
    · change 0 * 4 + 1 * 2 + r < 3 at hrow
      change 6 = 0 + (0 * 4 + 1 * 2 + r) * 2 + (0 + c) * 1 at he
      omega

end TritonAttention

/-! ## Audits -/

#axiomsClean ms_frame

#axiomsClean mixed_sparse_attention_structural

#axiomsClean witness_mixed_sparse

#axiomsClean pp_frame

#axiomsClean pp_shifted_frame

#axiomsClean triton_attention_preprocess_structural

#axiomsClean triton_attention_preprocess_shifted_structural

#axiomsClean fw_frame

#axiomsClean triton_attention_fwd_structural

#axiomsClean witness_preprocess

#axiomsClean witness_fwd

/--
info: Trust assumptions used by ms_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions ms_frame

/--
info: Trust assumptions used by mixed_sparse_attention_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions mixed_sparse_attention_structural

/--
info: Trust assumptions used by witness_mixed_sparse:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_mixed_sparse

/--
info: Trust assumptions used by pp_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions pp_frame

/--
info: Trust assumptions used by pp_shifted_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions pp_shifted_frame

/--
info: Trust assumptions used by triton_attention_preprocess_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_attention_preprocess_structural

/--
info: Trust assumptions used by triton_attention_preprocess_shifted_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_attention_preprocess_shifted_structural

/--
info: Trust assumptions used by fw_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions fw_frame

/--
info: Trust assumptions used by triton_attention_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_attention_fwd_structural

/--
info: Trust assumptions used by witness_preprocess:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_preprocess

/--
info: Trust assumptions used by witness_fwd:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_fwd

end VeriTile.Bench.Equiv.Examples.StructuralAttnCells
