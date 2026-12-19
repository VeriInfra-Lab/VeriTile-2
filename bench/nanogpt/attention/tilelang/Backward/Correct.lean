import bench.nanogpt.attention.Spec
import bench.nanogpt.attention.tilelang.Backward.Kernels
import VeriTile.Examples.FlashAttention1.Backward.Math
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Gemm
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Ops.Write
import VeriTile.TileLang.Ops.Atomic
import VeriTile.Triton.DSL.BoolTerms
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-! Real-semantics correctness for nanoGPT causal attention backward in TileLang (#209,
pinned upstream `examples/flash_attention/example_mha_bwd_bhsd.py`, census roots 2, 3, and 4:
`flashattn_bwd_preprocess`, `flashattn_bwd`, and `flashattn_bwd_postprocess`), directly reusing
the shared backward math specification (`VeriTile.Examples.FA1Backward.attentionBackwardReal4DCausal`,
`attentionBackwardReal4D`, `rowCorrectionMasked`, `dSMasked`, `probabilityMasked`, `dP`) and
forward specification (`bench/nanogpt/attention/Spec.lean`: `Spec.sdpa`, `Spec.defaultScale`).

## Architecture & Signed A5 Contract Usage
Every tile operator across all three backward kernels of `example_mha_bwd_bhsd.py` is executed
through the signed A5 contract layer (`VeriTile.TileLang.Ops`):
- **A5.2 (`Copy.lean`)**: `copyContract .triv` for all global↔shared, global↔fragment,
  fragment↔fragment (`qkT → qkT_cast` via `copyContract_read_cast`), fragment↔shared
  (`dsT_cast → dsT_shared`, `dv → dv_shared`, `dk → dk_shared`), shared↔global
  (`dv_shared → dV`, `dk_shared → dK`), and `flashattn_bwd_postprocess` (`dQ → dQ_out`).
- **A5.3 (`Gemm.lean`, `GemmSupportConservative.lean`)**: `gemmContract supportConservative`
  for all five `T.gemm` calls in `flashattn_bwd`:
  1. `K_shared @ qᵀ → qkT` (`ss`, `transA = false`, `transB = true`),
  2. `V_shared @ doᵀ → dsT` (`ss`, `transA = false`, `transB = true`),
  3. `qkT_cast @ do → dv` (`rs`, `transA = false`, `transB = false`),
  4. `dsT_cast @ q → dk` (`rs`, `transA = false`, `transB = false`),
  5. `dsT_sharedᵀ @ K_shared → dq` (`ss`, `transA = true`, `transB = false`).
- **A5.5 (`Reduce.lean`, `Write.lean`)**: `clearContract` for `T.clear` (`acc`, `dv`, `dk`, `qkT`,
  `dsT`, `dq`), `reduceContract .sum` (`dim = 1, clear = true`) for `T.reduce_sum(acc, delta, 1)`
  in `flashattn_bwd_preprocess`, and frozen `writeContract` (+ `writeContract_sound`) for the
  `T.Parallel` elementwise loops (`acc += o * do`, `exp2`, causal mask `if_then_else`,
  `dsT_cast = qkT * (dsT - delta) * sm_scale`).
- **A5.6 (`Atomic.lean`)**: `atomicRMW .add` (`gpu` scope, relaxed, `.fp32`) for every
  `T.atomic_add(dQ[bz, bx, k * block_N + i, j], dq[i, j])` event in `flashattn_bwd`, with
  exact permutation invariance (`applyEmissions_perm`) over all interleavings of grid atomic-add
  emissions.

## Machine-Checked AST Correspondence
`Correspondence.lean` compiles the quoted `Program` ASTs in `Kernels.lean` directly to the
contract runners proved here (`compileFlashAttnBwd`, `compileFlashAttnBwdPrep`,
`compileFlashAttnBwdPost`) and proves universal semantic equality plus two-sided one-line
mutation negative controls.

## Model Boundaries
1. **Exact-real `log₂(e)` constant**: upstream `example_mha_bwd_bhsd.py` writes
   `scale = (1.0 / dim) ** 0.5 * 1.44269504`. This proof uses exact real
   `log2Scale D = defaultScale D / Real.log 2` and base-2 LSE `lseBase2 lseNat = lseNat / ln 2`
   (matching upstream `flashattn_fwd` line 80: `logsum[i] = T.log2(logsum[i]) + scores_max[i] * scale`).
   No IEEE-754 fp16/fp32 or `TL_ENABLE_FAST_MATH: True` rounding claim is made (`RoundingModel.triv`).
2. **Exact tile divisibility**: `BwdConfig` requires `kvBlocks * blockM = T` and
   `qBlocks * blockN = T` (and `PrepConfig`/`PostConfig` require `seqBlocks * blk = T`,
   `dimBlocks * blk = D`), so global strides match `[B, H, T, D]` and `[B, H, T]` identically
   with zero out-of-bounds slicing.
3. **Erasable layout annotation**: `T.annotate_layout({dQ: make_dq_layout(dQ)})` (marked
   `erasable = true` by A3.6 `Program.tileOps`) is erased as a semantic skip in the value model.
4. **Atomic-add interleaving vs full concurrent memory model**: `bwd_events_all_perms_correct`
   proves that every permutation of all CTAs' signed A5.6 `atomicRMW .add` emissions produces the
   exact same final `dQ` state matching `attentionBackwardReal4DCausal.dQ`, while `bwd_grid_correct`
   executes CTAs in any `Nodup` covering schedule with disjoint `dK`/`dV` ownership; no full
   concurrent S4 warp-interleaved operational proof is claimed.
5. **Zero `#guard`-only region-name premises**: all region names are concrete `String`s
   discharged in-kernel by `decide`. -/
namespace VeriTile.Bench.NanoGPT.Attention.TileLang.Backward
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell FloatDType TileDType RoundingModel TileIndex BlockState)
open VeriTile.Triton.StreamingAccumulator (scaledScore)
open VeriTile.Examples.FA1Backward
open VeriTile.Examples (sliceBH)
open VeriTile.Bench.NanoGPT.Attention

noncomputable section

set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

/-! ### 1. Exact `exp2`/`log₂(e)` Algebra & `Delta = rowCorrectionMasked` Bridge -/

/-- Exact base-2 attention scale `(1 / √D) * log₂(e) = defaultScale D / Real.log 2`.
Upstream `example_mha_bwd_bhsd.py` approximates `1 / Real.log 2` by `1.44269504`. -/
def log2Scale (D : Nat) : ℝ := defaultScale D / Real.log 2

/-- Base-2 log-sum-exp `lse_base2[b, h, i] = lse_nat[b, h, i] / ln 2`, matching upstream
`example_mha_bwd_bhsd.py` `flashattn_fwd` line 80 (`T.log2(logsum[i]) + scores_max[i] * scale`). -/
def lseBase2 {B H T : Nat} (lseNat : TileIndex [B, H, T] → ℝ) : TileIndex [B, H, T] → ℝ :=
  fun idx => lseNat idx / Real.log 2

/-- Exact natural-log causal log-sum-exp for `[B, H, T, D]` tensors at `defaultScale D`. -/
def causalLseNat {B H T D : Nat} (q k : Tensor B H T D) : TileIndex [B, H, T] → ℝ :=
  fun (b, h, i, _) =>
    Real.log (Finset.univ.sum fun j : Fin T =>
      if j.val ≤ i.val then
        Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
          q (b, h, i, d, ⟨⟩) * k (b, h, j, d, ⟨⟩))
      else 0)

/-- Exact natural-log non-causal log-sum-exp for `[B, H, T, D]` tensors at `defaultScale D`. -/
def noncausalLseNat {B H T D : Nat} (q k : Tensor B H T D) : TileIndex [B, H, T] → ℝ :=
  fun (b, h, i, _) =>
    Real.log (Finset.univ.sum fun j : Fin T =>
      Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
        q (b, h, i, d, ⟨⟩) * k (b, h, j, d, ⟨⟩)))

/-- Core `exp2` ↔ `exp` identity for `flashattn_bwd` line 216:
`2^(dot * log2Scale D - lseNat / ln 2) = exp(defaultScale D * dot - lseNat)`. -/
theorem exp2_bwd_eq_exp (D : Nat) (dot lseNat : ℝ) :
    Real.exp ((dot * log2Scale D - lseNat / Real.log 2) * Real.log 2) =
      Real.exp (defaultScale D * dot - lseNat) := by
  have hlog2 : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
  unfold log2Scale
  congr 1
  field_simp [hlog2]

/-- Causal visibility predicate as a `Bool` function on `Fin T × Fin T`. -/
def bwdVisible (isCausal : Bool) {T : Nat} (qIdx kIdx : Fin T) : Bool :=
  if isCausal then decide (kIdx.val ≤ qIdx.val) else true

/-- Positivity of the causal softmax denominator `∑_{j ≤ i} exp(...)`. -/
theorem causal_denom_pos {B H T D : Nat} (q k : Tensor B H T D)
    (b : Fin B) (h : Fin H) (i : Fin T) :
    0 < Finset.univ.sum (fun j : Fin T =>
      if j.val ≤ i.val then
        Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
          q (b, h, i, d, ⟨⟩) * k (b, h, j, d, ⟨⟩))
      else 0) := by
  have hmem : i ∈ (Finset.univ : Finset (Fin T)) := Finset.mem_univ i
  have hle :
      (if i.val ≤ i.val then
        Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
          q (b, h, i, d, ⟨⟩) * k (b, h, i, d, ⟨⟩))
      else 0) ≤
      Finset.univ.sum (fun j : Fin T =>
        if j.val ≤ i.val then
          Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
            q (b, h, i, d, ⟨⟩) * k (b, h, j, d, ⟨⟩))
        else 0) :=
    Finset.single_le_sum (f := fun j : Fin T =>
        if j.val ≤ i.val then
          Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
            q (b, h, i, d, ⟨⟩) * k (b, h, j, d, ⟨⟩))
        else 0)
      (fun j _ => by by_cases h : j.val ≤ i.val <;> simp [h]; exact le_of_lt (Real.exp_pos _)) hmem
  have hpos :
      0 < (if i.val ≤ i.val then
        Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
          q (b, h, i, d, ⟨⟩) * k (b, h, i, d, ⟨⟩))
      else 0) := by
    simp [Real.exp_pos]
  linarith

/-- Positivity of the non-causal softmax denominator `∑_j exp(...)` when `0 < T`. -/
theorem noncausal_denom_pos {B H T D : Nat} (hT : 0 < T) (q k : Tensor B H T D)
    (b : Fin B) (h : Fin H) (i : Fin T) :
    0 < Finset.univ.sum (fun j : Fin T =>
      Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
        q (b, h, i, d, ⟨⟩) * k (b, h, j, d, ⟨⟩))) := by
  let j0 : Fin T := ⟨0, hT⟩
  have hle := Finset.single_le_sum (f := fun j : Fin T =>
    Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
      q (b, h, i, d, ⟨⟩) * k (b, h, j, d, ⟨⟩)))
    (fun j _ => le_of_lt (Real.exp_pos _)) (Finset.mem_univ j0)
  linarith [Real.exp_pos (defaultScale D * Finset.univ.sum fun d : Fin D =>
    q (b, h, i, d, ⟨⟩) * k (b, h, j0, d, ⟨⟩))]

/-- **Preprocess-to-Backward Math Bridge (Causal):**
For `O = Spec.sdpa q k v` and `lseNat = causalLseNat q k`, the row dot product
`∑_d O[b, h, i, d] * dO[b, h, i, d]` computed by `flashattn_bwd_preprocess` equals
`FA1Backward.rowCorrectionMasked` for causal attention! -/
theorem dot_sdpa_dO_eq_rowCorrectionCausal {B H T D : Nat}
    (q k v dO : Tensor B H T D) (b : Fin B) (h : Fin H) (i : Fin T) :
    (Finset.univ.sum fun d : Fin D =>
        sdpa q k v (b, h, i, d, ⟨⟩) * dO (b, h, i, d, ⟨⟩)) =
      rowCorrectionMasked (fun i j => decide (j.val ≤ i.val))
        (sliceBH q b h) (sliceBH k b h) (sliceBH v b h) (sliceBH dO b h)
        (sliceBHLSE (causalLseNat q k) b h) (defaultScale D) i := by
  have hden_pos := causal_denom_pos q k b h i
  have hden_ne : (Finset.univ.sum fun j : Fin T =>
      if j.val ≤ i.val then
        Real.exp (defaultScale D * Finset.univ.sum fun d : Fin D =>
          q (b, h, i, d, ⟨⟩) * k (b, h, j, d, ⟨⟩))
      else 0) ≠ 0 := ne_of_gt hden_pos
  unfold sdpa masked rowCorrectionMasked probabilityMasked probability dP
    scaledScore sliceBH sliceBHLSE causalLseNat
  simp only [Finset.sum_div, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  by_cases hle : j.val ≤ i.val
  · simp only [hle, ↓reduceIte, decide_true, Real.exp_sub, Real.exp_log hden_pos]
    conv_rhs => rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro d _
    ring
  · simp [hle]

/-- **Preprocess-to-Backward Math Bridge (Non-Causal):**
For unmasked `O = Spec.masked (fun _ _ => True) q k v` and `lseNat = noncausalLseNat q k`,
`∑_d O[b, h, i, d] * dO[b, h, i, d]` equals `FA1Backward.rowCorrection`. -/
theorem dot_unmasked_dO_eq_rowCorrection {B H T D : Nat} (hT : 0 < T)
    (q k v dO : Tensor B H T D) (b : Fin B) (h : Fin H) (i : Fin T) :
    (Finset.univ.sum fun d : Fin D =>
        masked (fun _ _ => True) q k v (b, h, i, d, ⟨⟩) * dO (b, h, i, d, ⟨⟩)) =
      rowCorrection
        (sliceBH q b h) (sliceBH k b h) (sliceBH v b h) (sliceBH dO b h)
        (sliceBHLSE (noncausalLseNat q k) b h) (defaultScale D) i := by
  have hden_pos := noncausal_denom_pos hT q k b h i
  unfold masked rowCorrection probability dP
    scaledScore sliceBH sliceBHLSE noncausalLseNat
  simp only [↓reduceIte, Finset.sum_div, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  simp only [Real.exp_sub, Real.exp_log hden_pos]
  conv_rhs => rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro d _
  ring

/-! ### 2. Dense/Strided Region Helpers, A5 Admissibility & List-Sum Bridges -/

/-- Exact 1D dense region helper. -/
def dense1D (space : Space) (name : String) (off M : Nat) (dt : TileDType) : Expr.Region :=
  { base := ⟨space, ⟨name⟩, off⟩, axes := [⟨M, 1⟩], dtype := dt }

/-- Exact 2D dense region helper. -/
def dense2D (space : Space) (name : String) (off M N : Nat) (dt : TileDType) : Expr.Region :=
  { base := ⟨space, ⟨name⟩, off⟩, axes := [⟨M, N⟩, ⟨N, 1⟩], dtype := dt }

/-- Exact 2D strided region helper (used for 2D sub-tiles of `[B, H, T, D]` in `flashattn_bwd_preprocess`). -/
def strided2D (space : Space) (name : String) (off M N stride0 : Nat) (dt : TileDType) : Expr.Region :=
  { base := ⟨space, ⟨name⟩, off⟩, axes := [⟨M, stride0⟩, ⟨N, 1⟩], dtype := dt }

private theorem addrAt_dense1D (sp : Space) (nm : String) (off M i : Nat) (dt : TileDType) :
    (dense1D sp nm off M dt).addrAt [i] = ⟨sp, ⟨nm⟩, off + i⟩ := by
  simp [dense1D, Expr.Region.addrAt, Expr.offsetOf]

private theorem pointAddr_dense1D (sp : Space) (nm : String) (off M i : Nat) (dt : TileDType) :
    (dense1D sp nm off M dt).pointAddr [i] = ⟨sp, ⟨nm⟩, off + i⟩ := by
  simp [dense1D, Expr.Region.pointAddr]

private theorem addrAt_dense2D (sp : Space) (nm : String) (off M N i j : Nat) (dt : TileDType) :
    (dense2D sp nm off M N dt).addrAt [i, j] = ⟨sp, ⟨nm⟩, off + (i * N + j)⟩ := by
  simp [dense2D, Expr.Region.addrAt, Expr.offsetOf]

private theorem pointAddr_dense2D (sp : Space) (nm : String) (off M N i j : Nat) (dt : TileDType) :
    (dense2D sp nm off M N dt).pointAddr [i, j] = ⟨sp, ⟨nm⟩, off + (i * N + j)⟩ := by
  simp [dense2D, Expr.Region.pointAddr]

private theorem addrAt_strided2D (sp : Space) (nm : String) (off M N s0 i j : Nat) (dt : TileDType) :
    (strided2D sp nm off M N s0 dt).addrAt [i, j] = ⟨sp, ⟨nm⟩, off + (i * s0 + j)⟩ := by
  simp [strided2D, Expr.Region.addrAt, Expr.offsetOf]

private theorem indices_nodup (ns : List Nat) : (Expr.indices ns).Nodup := by
  induction ns with
  | nil => simp [Expr.indices]
  | cons n ns ih =>
    simp only [Expr.indices]
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => ih.map (fun _ _ h => List.cons.inj h |>.2), ?_⟩
    exact List.nodup_range.pairwise_of_forall_ne fun i _ j _ hij => by
      intro x hx1 hx2
      rcases List.mem_map.1 hx1 with ⟨_, _, rfl⟩
      rcases List.mem_map.1 hx2 with ⟨_, _, hcons⟩
      exact hij (List.cons.inj hcons).1.symm

private theorem dense1D_addrs_nodup (sp : Space) (nm : String) (off M : Nat) (dt : TileDType) :
    (dense1D sp nm off M dt).addrs.Nodup := by
  unfold Expr.Region.addrs
  refine (indices_nodup _).map_on ?_
  intro a ha b hb hab
  have ha' := Expr.mem_indices.1 ha
  have hb' := Expr.mem_indices.1 hb
  rcases a with _ | ⟨i, _ | _⟩ <;> simp [dense1D, Expr.Region.extents, Expr.inBounds] at ha'
  rcases b with _ | ⟨j, _ | _⟩ <;> simp [dense1D, Expr.Region.extents, Expr.inBounds] at hb'
  rw [addrAt_dense1D, addrAt_dense1D] at hab
  have hoff : off + i = off + j := congrArg Addr.offset hab
  have : i = j := by omega
  subst this; rfl

private theorem dense1D_pointAddr_nodup (sp : Space) (nm : String) (off M : Nat) (dt : TileDType) :
    ((Expr.indices (dense1D sp nm off M dt).extents).map (dense1D sp nm off M dt).pointAddr).Nodup := by
  refine (indices_nodup _).map_on ?_
  intro a ha b hb hab
  have ha' := Expr.mem_indices.1 ha
  have hb' := Expr.mem_indices.1 hb
  rcases a with _ | ⟨i, _ | _⟩ <;> simp [dense1D, Expr.Region.extents, Expr.inBounds] at ha'
  rcases b with _ | ⟨j, _ | _⟩ <;> simp [dense1D, Expr.Region.extents, Expr.inBounds] at hb'
  rw [pointAddr_dense1D, pointAddr_dense1D] at hab
  have hoff : off + i = off + j := congrArg Addr.offset hab
  have : i = j := by omega
  subst this; rfl

private theorem dense2D_addrs_nodup (sp : Space) (nm : String) (off M N : Nat) (dt : TileDType) :
    (dense2D sp nm off M N dt).addrs.Nodup := by
  unfold Expr.Region.addrs
  refine (indices_nodup _).map_on ?_
  intro a ha b hb hab
  have ha' := Expr.mem_indices.1 ha
  have hb' := Expr.mem_indices.1 hb
  rcases a with _ | ⟨i1, _ | ⟨j1, _ | _⟩⟩ <;> simp [dense2D, Expr.Region.extents, Expr.inBounds] at ha'
  rcases b with _ | ⟨i2, _ | ⟨j2, _ | _⟩⟩ <;> simp [dense2D, Expr.Region.extents, Expr.inBounds] at hb'
  rw [addrAt_dense2D, addrAt_dense2D] at hab
  have hoff : off + (i1 * N + j1) = off + (i2 * N + j2) := congrArg Addr.offset hab
  have hlin : i1 * N + j1 = i2 * N + j2 := by omega
  have hj1 := ha'.2; have hj2 := hb'.2
  have hi : i1 = i2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (i1 + 1) * N ≤ i2 * N := Nat.mul_le_mul_right N hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (i2 + 1) * N ≤ i1 * N := Nat.mul_le_mul_right N hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  subst hi
  have hj : j1 = j2 := by omega
  subst hj; rfl

private theorem squeezeIdx_expand (ns js : List Nat) (h : Expr.inBounds js (Expr.squeeze ns) = true) :
    Expr.squeezeIdx ns (Expr.expand ns js) = js := by
  induction ns generalizing js with
  | nil =>
    cases js with
    | nil => rfl
    | cons _ _ => simp [Expr.squeeze, Expr.inBounds] at h
  | cons n ns ih =>
    by_cases hn : n = 1
    · simp only [Expr.squeeze, List.filter_cons, hn, ne_eq, not_true_eq_false, decide_false,
        Bool.false_eq_true, ↓reduceIte] at h
      simp [Expr.expand, Expr.squeezeIdx, hn, ih js h]
    · simp only [Expr.squeeze, List.filter_cons, hn, ne_eq, not_false_eq_true, decide_true,
        ↓reduceIte] at h
      cases js with
      | nil => simp [Expr.inBounds] at h
      | cons j js =>
        simp only [Expr.inBounds, Bool.and_eq_true] at h
        simp [Expr.expand, Expr.squeezeIdx, hn, ih js h.2]

private theorem copyIndices_nodup_of_addrs_nodup (dst : Expr.Region) (hnd : dst.addrs.Nodup) :
    ((copyIndices dst).map (fun j => dst.addrAt (Expr.expand dst.extents j))).Nodup := by
  unfold copyIndices
  refine (indices_nodup _).map_on ?_
  intro a ha b hb hab
  have ha' := Expr.mem_indices.1 ha
  have hb' := Expr.mem_indices.1 hb
  have hea : Expr.expand dst.extents a ∈ Expr.indices dst.extents :=
    Expr.mem_indices.2 (Expr.inBounds_expand ha')
  have heb : Expr.expand dst.extents b ∈ Expr.indices dst.extents :=
    Expr.mem_indices.2 (Expr.inBounds_expand hb')
  have heq : Expr.expand dst.extents a = Expr.expand dst.extents b :=
    List.inj_on_of_nodup_map hnd hea heb hab
  have h1 := squeezeIdx_expand dst.extents a ha'
  have h2 := squeezeIdx_expand dst.extents b hb'
  rw [← h1, heq, h2]

private theorem addrs_disjoint_of_space_or_region {r1 r2 : Expr.Region}
    (h : r1.base.space ≠ r2.base.space ∨ r1.base.region ≠ r2.base.region) :
    ∀ p ∈ r1.addrs, p ∉ r2.addrs := by
  intro p hp1 hp2
  rcases List.mem_map.1 hp1 with ⟨i1, _, rfl⟩
  rcases List.mem_map.1 hp2 with ⟨i2, _, heq⟩
  rcases h with hsp | hrg
  · exact hsp (congrArg Addr.space heq).symm
  · exact hrg (congrArg Addr.region heq).symm

private theorem all_not_contains_of_disjoint {r1 r2 : Expr.Region}
    (h : ∀ p ∈ r1.addrs, p ∉ r2.addrs) :
    r1.addrs.all (fun p => !r2.addrs.contains p) = true := by
  rw [List.all_eq_true]
  intro p hp
  simp only [Bool.not_eq_true', Bool.eq_false_iff, ne_eq, List.contains_iff_mem]
  exact h p hp

private theorem pointAddr_eq_addrAt_dense1D (sp : Space) (nm : String) (off M i : Nat) (dt : TileDType) :
    (dense1D sp nm off M dt).pointAddr [i] = (dense1D sp nm off M dt).addrAt [i] := by
  rw [pointAddr_dense1D, addrAt_dense1D]

private theorem pointAddr_eq_addrAt_dense2D (sp : Space) (nm : String) (off M N i j : Nat) (dt : TileDType) :
    (dense2D sp nm off M N dt).pointAddr [i, j] = (dense2D sp nm off M N dt).addrAt [i, j] := by
  rw [pointAddr_dense2D, addrAt_dense2D]

private theorem dense2D_pointAddr_nodup (sp : Space) (nm : String) (off M N : Nat) (dt : TileDType) :
    ((Expr.indices (dense2D sp nm off M N dt).extents).map (dense2D sp nm off M N dt).pointAddr).Nodup := by
  refine (indices_nodup _).map_on ?_
  intro a ha b hb hab
  have ha' := Expr.mem_indices.1 ha
  have hb' := Expr.mem_indices.1 hb
  rcases a with _ | ⟨i1, _ | ⟨j1, _ | _⟩⟩ <;> simp [dense2D, Expr.Region.extents, Expr.inBounds] at ha'
  rcases b with _ | ⟨i2, _ | ⟨j2, _ | _⟩⟩ <;> simp [dense2D, Expr.Region.extents, Expr.inBounds] at hb'
  rw [pointAddr_dense2D, pointAddr_dense2D] at hab
  have hoff : off + (i1 * N + j1) = off + (i2 * N + j2) := congrArg Addr.offset hab
  have hlin : i1 * N + j1 = i2 * N + j2 := by omega
  have hj1 := ha'.2; have hj2 := hb'.2
  have hi : i1 = i2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (i1 + 1) * N ≤ i2 * N := Nat.mul_le_mul_right N hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (i2 + 1) * N ≤ i1 * N := Nat.mul_le_mul_right N hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  subst hi
  have hj : j1 = j2 := by omega
  subst hj; rfl

private theorem pointIndex?_dense2D (sp : Space) (nm : String) (off M N i j : Nat) (dt : TileDType)
    (hi : i < M) (hj : j < N) :
    pointIndex? (dense2D sp nm off M N dt) ((dense2D sp nm off M N dt).addrAt [i, j]) = some [i, j] := by
  rw [← pointAddr_eq_addrAt_dense2D]
  exact pointIndex?_pointAddr (dense2D_pointAddr_nodup sp nm off M N dt)
    (Expr.mem_indices.2 (by simp [dense2D, Expr.Region.extents, Expr.inBounds, hi, hj]))

private theorem copy_read_store_idx (ag : Agent) {src dst : Expr.Region}
    {sf df : FloatDType} (hsf : floatDType? src.dtype = some sf) (hdf : floatDType? dst.dtype = some df)
    (hdst : isFragment dst.base.space = false)
    {σ σ' : DistState} (h : (copyContract .triv ag src dst).run σ = some σ')
    {idx : List Nat} (hs : Expr.inBounds idx src.extents = true) (hd : Expr.inBounds idx dst.extents = true) :
    σ'.cell (dst.addrAt idx) = floatCell df (some ((readFloat sf (σ.cell (src.addrAt idx))).unbotD 0)) :=
  copyContract_read_store .triv ag hsf hdf hdst h
    (Expr.select_points.2 ⟨hs, rfl⟩) (Expr.select_points.2 ⟨hd, rfl⟩)

private theorem copy_read_cast_idx (ag : Agent) {src dst : Expr.Region}
    {sf df : FloatDType} (hsf : floatDType? src.dtype = some sf) (hdf : floatDType? dst.dtype = some df)
    (hty : src.dtype ≠ dst.dtype) (hdst : isFragment dst.base.space = true)
    {σ σ' : DistState} (h : (copyContract .triv ag src dst).run σ = some σ')
    {idx : List Nat} (hs : Expr.inBounds idx src.extents = true) (hd : Expr.inBounds idx dst.extents = true) :
    σ'.cell (dst.addrAt idx) = floatCell df (RoundingModel.triv.roundW df (readFloat sf (σ.cell (src.addrAt idx)))) :=
  copyContract_read_cast .triv ag hsf hdf hty hdst h
    (Expr.select_points.2 ⟨hs, rfl⟩) (Expr.select_points.2 ⟨hd, rfl⟩)

private theorem dense2D_isFull (sp : Space) (nm : String) (M N : Nat) (dt : TileDType) :
    (dense2D sp nm 0 M N dt).isFull [M, N] = true := by
  simp [dense2D, Expr.Region.isFull, Expr.Region.layout, Expr.denseAxes]

private theorem dense1D_select (sp : Space) (nm : String) (off M i : Nat) (dt : TileDType)
    (hi : i < M) :
    (dense1D sp nm off M dt).select ([i].map fun x => .point (Int.ofNat x)) =
      .ok { dense1D sp nm off M dt with base := (dense1D sp nm off M dt).addrAt [i], axes := [] } :=
  Expr.select_points.2 ⟨by simp [dense1D, Expr.Region.extents, Expr.inBounds, hi], rfl⟩

private theorem dense2D_select (sp : Space) (nm : String) (off M N i j : Nat) (dt : TileDType)
    (hi : i < M) (hj : j < N) :
    (dense2D sp nm off M N dt).select ([i, j].map fun x => .point (Int.ofNat x)) =
      .ok { dense2D sp nm off M N dt with base := (dense2D sp nm off M N dt).addrAt [i, j], axes := [] } :=
  Expr.select_points.2 ⟨by simp [dense2D, Expr.Region.extents, Expr.inBounds, hi, hj], rfl⟩

private theorem strided2D_select (sp : Space) (nm : String) (off M N s0 i j : Nat) (dt : TileDType)
    (hi : i < M) (hj : j < N) :
    (strided2D sp nm off M N s0 dt).select ([i, j].map fun x => .point (Int.ofNat x)) =
      .ok { strided2D sp nm off M N s0 dt with
            base := (strided2D sp nm off M N s0 dt).addrAt [i, j], axes := [] } :=
  Expr.select_points.2 ⟨by simp [strided2D, Expr.Region.extents, Expr.inBounds, hi, hj], rfl⟩

private theorem mem_cells_dense1D (sp : Space) (nm : String) (off M i : Nat) (dt : TileDType)
    (hi : i < M) :
    (dense1D sp nm off M dt).addrAt [i] ∈ (dense1D sp nm off M dt).cells :=
  ⟨[i], _, dense1D_select sp nm off M i dt hi, rfl⟩

private theorem mem_cells_dense2D (sp : Space) (nm : String) (off M N i j : Nat) (dt : TileDType)
    (hi : i < M) (hj : j < N) :
    (dense2D sp nm off M N dt).addrAt [i, j] ∈ (dense2D sp nm off M N dt).cells :=
  ⟨[i, j], _, dense2D_select sp nm off M N i j dt hi hj, rfl⟩

private theorem mem_cells_iff_idx (r : Expr.Region) (p : Addr) :
    p ∈ r.cells ↔ ∃ idx, Expr.inBounds idx r.extents = true ∧ r.addrAt idx = p := by
  constructor
  · rintro ⟨idx, d, hsel, rfl⟩
    obtain ⟨hib, rfl⟩ := Expr.select_points.1 hsel
    exact ⟨idx, hib, rfl⟩
  · rintro ⟨idx, hib, rfl⟩
    exact ⟨idx, _, Expr.select_points.2 ⟨hib, rfl⟩, rfl⟩

private theorem range_map_some_sum (K : Nat) (f : Nat → ℝ) :
    (((List.range K).map fun k => (some (f k) : WithBot ℝ)) : List (WithBot ℝ)).sum =
      some (Finset.univ.sum fun k : Fin K => f k.val) := by
  induction K with
  | zero => rfl
  | succ K ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, List.map_singleton, List.sum_singleton,
      Fin.sum_univ_castSucc]
    rfl

private theorem wmul_some (a b : ℝ) : wmul (some a) (some b) = some (a * b) := rfl

private theorem gemmDot_eq_some_sum (A B : Expr.Region) (transA transB : Bool)
    (K m n : Nat) (σ : DistState) (f g : Nat → ℝ)
    (hA : ∀ k < K, realValue (σ.cell (gemmA A transA m k)) = some (f k))
    (hB : ∀ k < K, realValue (σ.cell (gemmB B transB k n)) = some (g k)) :
    gemmDot A B transA transB K m n σ =
      some (Finset.univ.sum fun k : Fin K => f k.val * g k.val) := by
  unfold gemmDot
  have hmap : ((List.range K).map fun k =>
      wmul (realValue (σ.cell (gemmA A transA m k))) (realValue (σ.cell (gemmB B transB k n)))) =
      (List.range K).map fun k => (some (f k * g k) : WithBot ℝ) := by
    apply List.map_congr_left
    intro k hk
    have hk' := List.mem_range.1 hk
    rw [hA k hk', hB k hk', wmul_some]
  rw [hmap]
  exact range_map_some_sum K (fun k => f k * g k)

private theorem readFloat_floatCell (f : FloatDType) (v : WithBot ℝ) :
    readFloat f (floatCell f v) = v := by
  cases f <;> rfl

private theorem realValue_floatCell (f : FloatDType) (v : WithBot ℝ) :
    realValue (floatCell f v) = v := by
  cases f <;> rfl

private theorem foldl_sum_some (init : ℝ) (xs : List ℝ) :
    (xs.map (fun r => (some r : WithBot ℝ))).foldl
      (fun (acc y : WithBot ℝ) => lift₂ (· + ·) acc (WithBot.map id y)) (some init : WithBot ℝ) =
      (some (init + xs.sum) : WithBot ℝ) := by
  induction xs generalizing init with
  | nil => simp [List.foldl]
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    change List.foldl (fun (acc y : WithBot ℝ) => lift₂ (· + ·) acc (WithBot.map id y))
      (lift₂ (· + ·) (some init : WithBot ℝ) (WithBot.map id (some x : WithBot ℝ)))
      (xs.map (fun r => (some r : WithBot ℝ))) = _
    have hstep : lift₂ (· + ·) (some init : WithBot ℝ) (WithBot.map id (some x : WithBot ℝ)) =
        (some (init + x) : WithBot ℝ) := rfl
    rw [hstep]
    exact (ih (init + x)).trans (by rw [add_assoc])

private theorem reduceKind_sum_fold_range {N : Nat} (hN : 0 < N) (f : Nat → ℝ) :
    ReduceKind.sum.fold ((List.range N).map fun j => (some (f j) : WithBot ℝ)) =
      some (Finset.univ.sum fun j : Fin N => f j.val) := by
  cases N with
  | zero => omega
  | succ N =>
    have hrange : List.range (N + 1) = 0 :: (List.range N).map Nat.succ := List.range_succ_eq_map
    rw [hrange, List.map_cons, List.map_map]
    simp only [ReduceKind.fold, ReduceKind.pre, ReduceKind.op]
    have hmap : List.map ((fun j => (some (f j) : WithBot ℝ)) ∘ Nat.succ) (List.range N) =
        ((List.range N).map (fun j => f (j + 1))).map (fun r => (some r : WithBot ℝ)) := by
      rw [List.map_map]; rfl
    have hfold : List.foldl (fun (acc y : WithBot ℝ) => lift₂ (· + ·) acc (WithBot.map id y))
        (WithBot.map id (some (f 0) : WithBot ℝ))
        (List.map ((fun j => (some (f j) : WithBot ℝ)) ∘ Nat.succ) (List.range N)) =
        (some (f 0 + ((List.range N).map (fun j => f (j + 1))).sum) : WithBot ℝ) :=
      (congrArg (List.foldl (fun (acc y : WithBot ℝ) => lift₂ (· + ·) acc (WithBot.map id y))
        (some (f 0) : WithBot ℝ)) hmap).trans
        (foldl_sum_some (f 0) ((List.range N).map (fun j => f (j + 1))))
    rw [hfold]
    congr 1
    rw [Fin.sum_univ_succ]
    congr 1
    clear hN hrange hmap hfold
    induction N with
    | zero => simp
    | succ M ih =>
      rw [List.range_succ, List.map_append, List.sum_append, ih, List.map_singleton,
        List.sum_singleton, Fin.sum_univ_castSucc]
      rfl

/-! ### 3. Signed A5.6 `atomicRMW .add` Emission Application & Permutation Invariance -/

/-- Apply one A5.6 `Emission` to `DistState` (for `.update f` at `p`, applies `f` to `σ.cell p`). -/
def applyEmission (e : Emission) (σ : DistState) : DistState :=
  match e.event, e.data with
  | .access .update p _, .update f =>
    { σ with cell := fun q => if q = p then f (σ.cell p) else σ.cell q }
  | _, _ => σ

/-- Apply a list of `Emission`s sequentially from left to right. -/
def applyEmissions (es : List Emission) (σ : DistState) : DistState :=
  es.foldl (fun s e => applyEmission e s) σ

/-- Predicate certifying an emission is a signed A5.6 `.fp32` `atomicRMW .add`. -/
def IsFp32AtomicAdd (e : Emission) : Prop :=
  ∃ (ag : Agent) (p : Addr) (v : ℝ), e = ⟨ag, .access .update p (.atomic .gpu .relaxed),
    .update (AtomicKind.add.apply (floatCell .fp32 (some v)))⟩

/-- Two `.fp32` `AtomicKind.add.apply` updates commute on every `MemCell` (both finite `.fp32`
cells and non-`.fp32` / `⊥` cells). -/
theorem atomicAdd_fp32_comm (a b : ℝ) (old : MemCell) :
    AtomicKind.add.apply (floatCell .fp32 (some b))
      (AtomicKind.add.apply (floatCell .fp32 (some a)) old) =
    AtomicKind.add.apply (floatCell .fp32 (some a))
      (AtomicKind.add.apply (floatCell .fp32 (some b)) old) := by
  unfold AtomicKind.apply
  change floatCell .fp32 (lift₂ (· + ·) (readFloat .fp32 (floatCell .fp32 (lift₂ (· + ·) (readFloat .fp32 old) (some a)))) (some b)) =
    floatCell .fp32 (lift₂ (· + ·) (readFloat .fp32 (floatCell .fp32 (lift₂ (· + ·) (readFloat .fp32 old) (some b)))) (some a))
  rw [readFloat_floatCell, readFloat_floatCell]
  cases readFloat .fp32 old with
  | bot => rfl
  | coe c =>
    show floatCell .fp32 (some ((c + a) + b)) = floatCell .fp32 (some ((c + b) + a))
    rw [add_right_comm]

/-- Any two `.fp32` `atomicRMW .add` emissions commute on every `DistState`. -/
theorem applyEmission_comm_of_fp32Add {e1 e2 : Emission}
    (h1 : IsFp32AtomicAdd e1) (h2 : IsFp32AtomicAdd e2) (σ : DistState) :
    applyEmission e2 (applyEmission e1 σ) = applyEmission e1 (applyEmission e2 σ) := by
  rcases h1 with ⟨ag1, p1, v1, rfl⟩
  rcases h2 with ⟨ag2, p2, v2, rfl⟩
  simp only [applyEmission]
  congr 1
  funext q
  by_cases h1q : q = p1 <;> by_cases h2q : q = p2
  · subst h1q; subst h2q
    simp only [↓reduceIte]
    exact atomicAdd_fp32_comm v1 v2 (σ.cell q)
  · subst h1q; simp [h2q]
  · subst h2q; simp [h1q]
  · simp [h1q, h2q]

/-- **Permutation Invariance of Signed A5.6 `.fp32` `atomicRMW .add` Emissions:**
Any permutation `es'.Perm es` of `.fp32` `atomicRMW .add` emissions produces the identical
final `DistState`. -/
theorem applyEmissions_perm {es es' : List Emission}
    (hperm : es'.Perm es) (hall : ∀ e ∈ es, IsFp32AtomicAdd e) (σ : DistState) :
    applyEmissions es' σ = applyEmissions es σ := by
  induction hperm generalizing σ with
  | nil => rfl
  | cons x h ih =>
    simp only [applyEmissions, List.foldl_cons]
    exact ih (fun e he => hall e (List.mem_cons_of_mem x he)) (applyEmission x σ)
  | swap x y l =>
    simp only [applyEmissions, List.foldl_cons]
    have hx : IsFp32AtomicAdd x := hall x (by simp)
    have hy : IsFp32AtomicAdd y := hall y (by simp)
    rw [applyEmission_comm_of_fp32Add hy hx σ]
  | @trans l1 l2 l3 h12 h23 ih1 ih2 =>
    have hall2 : ∀ e ∈ l2, IsFp32AtomicAdd e := fun e he => hall e (h23.subset he)
    exact (ih1 hall2 σ).trans (ih2 hall σ)

theorem applyEmissions_append (es1 es2 : List Emission) (σ : DistState) :
    applyEmissions (es1 ++ es2) σ = applyEmissions es2 (applyEmissions es1 σ) := by
  simp [applyEmissions, List.foldl_append]

/-- Real-valued sum of all `.fp32` `atomicRMW .add` payloads targeting address `p`. -/
def atomicAddPayloadAt (p : Addr) : Emission → ℝ
  | ⟨_, .access .update q _, .update f⟩ =>
    if q = p then (readFloat .fp32 (f (floatCell .fp32 (some 0)))).unbotD 0 else 0
  | _ => 0

theorem atomicAddPayloadAt_eq (ag : Agent) (p q : Addr) (v : ℝ) :
    atomicAddPayloadAt p ⟨ag, .access .update q (.atomic .gpu .relaxed),
      .update (AtomicKind.add.apply (floatCell .fp32 (some v)))⟩ =
      if q = p then v else 0 := by
  unfold atomicAddPayloadAt
  by_cases h : q = p
  · subst h
    simp only [↓reduceIte]
    show (readFloat .fp32 (floatCell .fp32 (some (0 + v)))).unbotD 0 = v
    rw [readFloat_floatCell]
    simp
  · simp [h]

theorem applyEmissions_cell_fp32 {es : List Emission}
    (hall : ∀ e ∈ es, IsFp32AtomicAdd e) (σ : DistState) (p : Addr) (v0 : ℝ)
    (h0 : σ.cell p = floatCell .fp32 (some v0)) :
    (applyEmissions es σ).cell p =
      floatCell .fp32 (some (v0 + (es.map (atomicAddPayloadAt p)).sum)) := by
  induction es generalizing σ v0 with
  | nil => simp [applyEmissions, h0]
  | cons e es ih =>
    simp only [applyEmissions, List.foldl_cons, List.map_cons, List.sum_cons]
    rcases hall e (by simp) with ⟨ag, q, v, rfl⟩
    have hcell : (applyEmission ⟨ag, .access .update q (.atomic .gpu .relaxed),
        .update (AtomicKind.add.apply (floatCell .fp32 (some v)))⟩ σ).cell p =
        floatCell .fp32 (some (v0 + (if q = p then v else 0))) := by
      simp only [applyEmission]
      by_cases hqp : q = p
      · subst hqp
        simp only [↓reduceIte, h0]
        show floatCell .fp32 (lift₂ (· + ·) (readFloat .fp32 (floatCell .fp32 (some v0))) (some v)) =
          floatCell .fp32 (some (v0 + v))
        rw [readFloat_floatCell]; rfl
      · simp [Ne.symm hqp, hqp, h0]
    rw [atomicAddPayloadAt_eq]
    have hrec := ih (fun x hx => hall x (List.mem_cons_of_mem _ hx)) _ (v0 + if q = p then v else 0) hcell
    simpa [applyEmissions, add_assoc] using hrec

theorem applyEmissions_cell_frame {es : List Emission}
    (hall : ∀ e ∈ es, IsFp32AtomicAdd e) (σ : DistState) (p : Addr)
    (hnone : ∀ e ∈ es, match e.event with | .access .update q _ => q ≠ p | _ => True) :
    (applyEmissions es σ).cell p = σ.cell p := by
  induction es generalizing σ with
  | nil => rfl
  | cons e es ih =>
    simp only [applyEmissions, List.foldl_cons]
    rcases hall e (by simp) with ⟨ag, q, v, rfl⟩
    have hne : q ≠ p := hnone ⟨ag, .access .update q (.atomic .gpu .relaxed),
      .update (AtomicKind.add.apply (floatCell .fp32 (some v)))⟩ (by simp)
    have h1 : (applyEmission ⟨ag, .access .update q (.atomic .gpu .relaxed),
        .update (AtomicKind.add.apply (floatCell .fp32 (some v)))⟩ σ).cell p = σ.cell p := by
      simp [applyEmission, Ne.symm hne]
    exact (ih (fun x hx => hall x (List.mem_cons_of_mem _ hx)) _
      (fun x hx => hnone x (List.mem_cons_of_mem _ hx))).trans h1

/-! ### 4. Global Tensor Indexing & State Predicates -/

/-- Exact `[B, H, T, D]` row-major global address (`rank = 0`). -/
def global4DAddr (H T D : Nat) (nm : String) (b h s d : Nat) : Addr :=
  ⟨.global 0, ⟨nm⟩, ((b * H + h) * T + s) * D + d⟩

/-- Exact `[B, H, T]` row-major global address (`rank = 0`). -/
def global3DAddr (H T : Nat) (nm : String) (b h s : Nat) : Addr :=
  ⟨.global 0, ⟨nm⟩, (b * H + h) * T + s⟩

/-- A `[B, H, T, D]` tensor is loaded in global memory at dtype `fd` (exact finite values). -/
def Tensor4DLoaded {B H T D : Nat} (nm : String) (fd : FloatDType) (σ : DistState)
    (x : Tensor B H T D) : Prop :=
  ∀ (b : Fin B) (h : Fin H) (s : Fin T) (d : Fin D),
    σ.cell (global4DAddr H T D nm b.val h.val s.val d.val) =
      floatCell fd (some (x (b, h, s, d, ⟨⟩)))

/-- A `[B, H, T]` tensor is loaded in global memory at dtype `fd` (exact finite values). -/
def Tensor3DLoaded {B H T : Nat} (nm : String) (fd : FloatDType) (σ : DistState)
    (x : TileIndex [B, H, T] → ℝ) : Prop :=
  ∀ (b : Fin B) (h : Fin H) (s : Fin T),
    σ.cell (global3DAddr H T nm b.val h.val s.val) =
      floatCell fd (some (x (b, h, s, ⟨⟩)))

private theorem nat_mul_add_inj {a1 a2 b1 b2 N : Nat} (hb1 : b1 < N) (hb2 : b2 < N)
    (h : a1 * N + b1 = a2 * N + b2) : a1 = a2 ∧ b1 = b2 := by
  have ha : a1 = a2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (a1 + 1) * N ≤ a2 * N := Nat.mul_le_mul_right N hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (a2 + 1) * N ≤ a1 * N := Nat.mul_le_mul_right N hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  subst ha; exact ⟨rfl, by omega⟩

private theorem dense2D_not_mem_of_ne {sp : Space} {nm : String} {off M N : Nat} {dt : TileDType}
    {p : Addr} (h : p.space ≠ sp ∨ p.region ≠ ⟨nm⟩) :
    p ∉ (dense2D sp nm off M N dt).cells := by
  intro hp
  obtain ⟨_, _, hsel, rfl⟩ := hp
  have hb := Expr.Region.select_base hsel
  rcases h with hsp | hrg
  · exact hsp hb.1
  · exact hrg hb.2.1

private theorem dense1D_not_mem_of_ne {sp : Space} {nm : String} {off M : Nat} {dt : TileDType}
    {p : Addr} (h : p.space ≠ sp ∨ p.region ≠ ⟨nm⟩) :
    p ∉ (dense1D sp nm off M dt).cells := by
  intro hp
  obtain ⟨_, _, hsel, rfl⟩ := hp
  have hb := Expr.Region.select_base hsel
  rcases h with hsp | hrg
  · exact hsp hb.1
  · exact hrg hb.2.1

private theorem copy_frame_not_mem (R : RoundingModel) (ag : Agent) {src dst : Expr.Region}
    {σ σ' : DistState} (h : (copyContract R ag src dst).run σ = some σ') {p : Addr}
    (hp : p ∉ dst.cells) : σ'.cell p = σ.cell p :=
  (copyContract_sound R ag src dst).frame h fun hm => hp (copyContract_writes_subset R ag src dst σ hm)

private theorem gemm_frame_not_mem (supp : GemmSupport) (ag : Agent) {A B C : Expr.Region}
    {aA aB aC : List Nat} {tA tB cl : Bool} {σ σ' : DistState}
    (h : (gemmContract supp ag A B C aA aB aC tA tB cl).run σ = some σ') {p : Addr}
    (hp : p ∉ C.cells) : σ'.cell p = σ.cell p :=
  (gemmContract_sound supp ag A B C aA aB aC tA tB cl).frame h fun hm =>
    hp (gemmContract_writes_subset supp ag A B C aA aB aC tA tB cl σ hm)

private theorem write_frame_not_mem {agent : Agent} {ok : Prop} [Decidable ok]
    {R W : Set Addr} {g : (Addr → MemCell) → Addr → MemCell}
    {σ σ' : DistState} (h : (writeContract agent ok R W g).run σ = some σ')
    {p : Addr} (hp : p ∉ W) : σ'.cell p = σ.cell p := by
  obtain ⟨_, rfl⟩ := writeContract_run h
  exact overlay_cell_of_not_mem σ _ hp

/-! ### 5. Stage 1: `flashattn_bwd_preprocess` (`Delta = ∑_d O * dO`) -/

/-- Launch and tiling geometry for `flashattn_bwd_preprocess` (`blk = 32` in upstream). -/
structure PrepConfig where
  B : Nat
  H : Nat
  T : Nat
  D : Nat
  blk : Nat
  seqBlocks : Nat
  dimBlocks : Nat
  hB : 0 < B
  hH : 0 < H
  hT : 0 < T
  hD : 0 < D
  hBlk : 0 < blk
  hSeqDiv : seqBlocks * blk = T
  hDimDiv : dimBlocks * blk = D

namespace PrepConfig

def cta (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) : Cta :=
  ⟨0, [bz.val, bx.val, by_.val]⟩

def agent (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) : Agent :=
  .cta (cfg.cta bz bx by_)

def frag2D (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks)
    (nm : String) (dt : TileDType) : Expr.Region :=
  dense2D (.fragment (cfg.cta bz bx by_)) nm 0 cfg.blk cfg.blk dt

def frag1D (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks)
    (nm : String) (dt : TileDType) : Expr.Region :=
  dense1D (.fragment (cfg.cta bz bx by_)) nm 0 cfg.blk dt

def oReg (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) :=
  cfg.frag2D bz bx by_ "o" .fp16

def doReg (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) :=
  cfg.frag2D bz bx by_ "do" .fp16

def accReg (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) :=
  cfg.frag2D bz bx by_ "acc" .fp32

def deltaReg (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) :=
  cfg.frag1D bz bx by_ "delta" .fp32

def global4DTile (cfg : PrepConfig) (nm : String) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.seqBlocks) (k : Nat) : Expr.Region :=
  strided2D (.global 0) nm
    (((bz.val * cfg.H + bx.val) * cfg.T + by_.val * cfg.blk) * cfg.D + k * cfg.blk)
    cfg.blk cfg.blk cfg.D .fp16

def deltaGlobalTile (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.seqBlocks) : Expr.Region :=
  dense1D (.global 0) "Delta"
    ((bz.val * cfg.H + bx.val) * cfg.T + by_.val * cfg.blk) cfg.blk .fp32

end PrepConfig

/-- Elementwise `T.Parallel(blk, blk)` step `acc[i, j] += o[i, j] * do[i, j]` via frozen A5.5 `writeContract`. -/
def prepMulAddContract (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.seqBlocks) : Contract :=
  let ag := cfg.agent bz bx by_
  let oR := cfg.oReg bz bx by_
  let doR := cfg.doReg bz bx by_
  let accR := cfg.accReg bz bx by_
  writeContract ag True (oR.cells ∪ doR.cells ∪ accR.cells) accR.cells fun f p =>
    match pointIndex? accR p with
    | some [i, j] =>
      let av := readFloat .fp32 (f (accR.addrAt [i, j]))
      let ov := readFloat .fp16 (f (oR.addrAt [i, j]))
      let dov := readFloat .fp16 (f (doR.addrAt [i, j]))
      floatCell .fp32 (lift₂ (· + ·) av (lift₂ (· * ·) ov dov))
    | _ => f p

/-- One `k`-iteration of `flashattn_bwd_preprocess`: copy `O`, copy `dO`, `acc += o * do`. -/
def prepStep (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.seqBlocks) (k : Nat) (σ : DistState) : Option DistState := do
  let ag := cfg.agent bz bx by_
  let σ1 ← (copyContract .triv ag (cfg.global4DTile "O" bz bx by_ k) (cfg.oReg bz bx by_)).run σ
  let σ2 ← (copyContract .triv ag (cfg.global4DTile "dO" bz bx by_ k) (cfg.doReg bz bx by_)).run σ1
  (prepMulAddContract cfg bz bx by_).run σ2

/-- Complete CTA execution of `flashattn_bwd_preprocess`. -/
def runPrepCTA (cfg : PrepConfig) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.seqBlocks) (σ : DistState) : Option DistState := do
  let ag := cfg.agent bz bx by_
  let σ0 ← (clearContract ag (cfg.accReg bz bx by_)).run σ
  let σL ← (List.range cfg.dimBlocks).foldlM (fun s k => prepStep cfg bz bx by_ k s) σ0
  let σR ← (reduceContract .sum ag (cfg.accReg bz bx by_) (cfg.deltaReg bz bx by_) 1 true).run σL
  (copyContract .triv ag (cfg.deltaReg bz bx by_) (cfg.deltaGlobalTile bz bx by_)).run σR

/-- Whole-grid execution of `flashattn_bwd_preprocess` over an arbitrary CTA schedule. -/
def runPrepGrid (cfg : PrepConfig) (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks))
    (σ : DistState) : Option DistState :=
  sched.foldlM (fun s ⟨bz, bx, by_⟩ => runPrepCTA cfg bz bx by_ s) σ

private theorem prep_copyAdmits_g2f (cfg : PrepConfig) (nm : String)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) (k : Nat)
    (dstNm : String) :
    copyAdmits (cfg.agent bz bx by_) (cfg.global4DTile nm bz bx by_ k)
      (cfg.frag2D bz bx by_ dstNm .fp16) = true := by
  unfold copyAdmits
  have hdis := all_not_contains_of_disjoint
    (r1 := cfg.global4DTile nm bz bx by_ k) (r2 := cfg.frag2D bz bx by_ dstNm .fp16)
    (addrs_disjoint_of_space_or_region (Or.inl (by simp [PrepConfig.global4DTile, PrepConfig.frag2D,
      strided2D, dense2D])))
  have hnd := copyIndices_nodup_of_addrs_nodup (cfg.frag2D bz bx by_ dstNm .fp16)
    (dense2D_addrs_nodup _ _ _ _ _ _)
  rw [hdis, decide_eq_true hnd]
  simp [PrepConfig.agent, PrepConfig.cta, PrepConfig.global4DTile, PrepConfig.frag2D, strided2D, dense2D,
    copySpace, copyDTypes, isFragment, Expr.Region.extents, Agent.cta?]

private theorem prep_copyAdmits_delta2g (cfg : PrepConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) :
    copyAdmits (cfg.agent bz bx by_) (cfg.deltaReg bz bx by_)
      (cfg.deltaGlobalTile bz bx by_) = true := by
  unfold copyAdmits
  have hdis := all_not_contains_of_disjoint
    (r1 := cfg.deltaReg bz bx by_) (r2 := cfg.deltaGlobalTile bz bx by_)
    (addrs_disjoint_of_space_or_region (Or.inl (by simp [PrepConfig.deltaReg, PrepConfig.frag1D,
      PrepConfig.deltaGlobalTile, dense1D])))
  have hnd := copyIndices_nodup_of_addrs_nodup (cfg.deltaGlobalTile bz bx by_)
    (dense1D_addrs_nodup _ _ _ _ _)
  rw [hdis, decide_eq_true hnd]
  simp [PrepConfig.agent, PrepConfig.cta, PrepConfig.deltaReg, PrepConfig.frag1D, PrepConfig.deltaGlobalTile,
    dense1D, copySpace, copyDTypes, isFragment, Expr.Region.extents, Agent.cta?]

private theorem prep_reduceOk (cfg : PrepConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) :
    ReduceOk (cfg.agent bz bx by_) (cfg.accReg bz bx by_) (cfg.deltaReg bz bx by_) 1 := by
  refine ⟨by simp [PrepConfig.accReg, PrepConfig.frag2D, dense2D], Or.inl ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [PrepConfig.accReg, PrepConfig.deltaReg, PrepConfig.frag2D, PrepConfig.frag1D, dense2D, dense1D]
  · simpa [PrepConfig.accReg, PrepConfig.frag2D, dense2D, Expr.Region.extents] using cfg.hBlk
  · simp [PrepConfig.accReg, PrepConfig.frag2D, dense2D, floatDType?]
  · simp [PrepConfig.deltaReg, PrepConfig.frag1D, dense1D, floatDType?]
  · simp [PrepConfig.accReg, PrepConfig.deltaReg, PrepConfig.frag2D, PrepConfig.frag1D,
      dense2D, dense1D, reduceSpaces]
  · rfl
  · simp [PrepConfig.agent, PrepConfig.accReg, PrepConfig.frag2D, dense2D,
      ViewName.visible_iff_accessible, Accessible, Agent.within, Agent.cta?]
  · simp [PrepConfig.agent, PrepConfig.deltaReg, PrepConfig.frag1D, dense1D,
      ViewName.visible_iff_accessible, Accessible, Agent.within, Agent.cta?]
  · exact dense1D_pointAddr_nodup _ _ _ _ _

private theorem prep_cta_preserves_global_except (cfg : PrepConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks)
    {σ σ' : DistState} (hrun : runPrepCTA cfg bz bx by_ σ = some σ') :
    ∀ p : Addr, p ∉ (cfg.deltaGlobalTile bz bx by_).cells → p.space = .global 0 →
      σ'.cell p = σ.cell p := by
  intro p hp hsp
  unfold runPrepCTA at hrun
  dsimp only at hrun
  cases h0 : (clearContract (cfg.agent bz bx by_) (cfg.accReg bz bx by_)).run σ with
  | none => simp [h0] at hrun
  | some σ0 =>
    rw [h0] at hrun
    simp only [Option.bind_eq_bind, Option.bind_some] at hrun
    cases hL : (List.range cfg.dimBlocks).foldlM (fun s k => prepStep cfg bz bx by_ k s) σ0 with
    | none => simp [hL] at hrun
    | some σL =>
      rw [hL] at hrun
      simp only [Option.bind_some] at hrun
      cases hR : (reduceContract .sum (cfg.agent bz bx by_) (cfg.accReg bz bx by_)
          (cfg.deltaReg bz bx by_) 1 true).run σL with
      | none => simp [hR] at hrun
      | some σR =>
        rw [hR] at hrun
        simp only [Option.bind_some] at hrun
        have hf4 : σ'.cell p = σR.cell p :=
          copy_frame_not_mem .triv _ hrun hp
        have hf3 : σR.cell p = σL.cell p :=
          (reduceContract_sound .sum _ _ _ _ _).frame hR (by
            rintro ⟨o, _, rfl⟩; simp [PrepConfig.deltaReg, PrepConfig.frag1D, dense1D,
              Expr.Region.pointAddr] at hsp)
        have hf1 : σ0.cell p = σ.cell p :=
          (clearContract_sound _ _).frame h0 (by
            intro hmem
            have := Expr.Region.space_of_mem_cells hmem
            simp [PrepConfig.accReg, PrepConfig.frag2D, dense2D, hsp] at this)
        have hf2 : σL.cell p = σ0.cell p := by
          clear hrun hR hf4 hf3 hf1 h0
          suffices ∀ (ks : List Nat) (s0 s1 : DistState),
              ks.foldlM (fun s k => prepStep cfg bz bx by_ k s) s0 = some s1 →
              s1.cell p = s0.cell p from this _ σ0 σL hL
          intro ks
          induction ks with
          | nil => intro s0 s1 h; cases h; rfl
          | cons k ks ih =>
            intro s0 s1 h
            simp only [List.foldlM_cons, Option.bind_eq_bind] at h
            cases hs : prepStep cfg bz bx by_ k s0 with
            | none => simp [hs] at h
            | some sm =>
              rw [hs] at h; simp only [Option.bind_some] at h
              have hstep : sm.cell p = s0.cell p := by
                unfold prepStep at hs
                dsimp only at hs
                cases ha : (copyContract .triv (cfg.agent bz bx by_)
                    (cfg.global4DTile "O" bz bx by_ k) (cfg.oReg bz bx by_)).run s0 with
                | none => simp [ha] at hs
                | some sa =>
                  rw [ha] at hs; simp only [Option.bind_eq_bind, Option.bind_some] at hs
                  cases hb : (copyContract .triv (cfg.agent bz bx by_)
                      (cfg.global4DTile "dO" bz bx by_ k) (cfg.doReg bz bx by_)).run sa with
                  | none => simp [hb] at hs
                  | some sb =>
                    rw [hb] at hs; simp only [Option.bind_some] at hs
                    have hfa : sa.cell p = s0.cell p := copy_frame_not_mem .triv _ ha (by
                      intro hm; have := Expr.Region.space_of_mem_cells hm
                      simp [PrepConfig.oReg, PrepConfig.frag2D, dense2D, hsp] at this)
                    have hfb : sb.cell p = sa.cell p := copy_frame_not_mem .triv _ hb (by
                      intro hm; have := Expr.Region.space_of_mem_cells hm
                      simp [PrepConfig.doReg, PrepConfig.frag2D, dense2D, hsp] at this)
                    have hfc : sm.cell p = sb.cell p := write_frame_not_mem (by unfold prepMulAddContract at hs; exact hs) (by
                      intro hm; have := Expr.Region.space_of_mem_cells hm
                      simp [PrepConfig.accReg, PrepConfig.frag2D, dense2D, hsp] at this)
                    exact hfc.trans (hfb.trans hfa)
              exact (ih sm s1 h).trans hstep
        exact hf4.trans (hf3.trans (hf2.trans hf1))

/-- **Stage 1 Per-CTA Correctness (`flashattn_bwd_preprocess`):**
Every CTA `(bz, bx, by_)` completes through signed A5.2/A5.5 contracts, writes exact `.fp32`
`Delta[bz, bx, by_*blk + i] = ∑_{d < D} O[bz, bx, row, d] * dO[bz, bx, row, d]`, and preserves
every global cell outside its `Delta` tile. -/
theorem prep_cta_correct (cfg : PrepConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks)
    (oTensor doTensor : Tensor cfg.B cfg.H cfg.T cfg.D) (σ : DistState)
    (hO : Tensor4DLoaded "O" .fp16 σ oTensor) (hDO : Tensor4DLoaded "dO" .fp16 σ doTensor) :
    ∃ σ', runPrepCTA cfg bz bx by_ σ = some σ' ∧
      (∀ (i : Fin cfg.blk),
        let row : Fin cfg.T := ⟨by_.val * cfg.blk + i.val, by
          have hby := by_.isLt; have hi := i.isLt
          have hmul : (by_.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk :=
            Nat.mul_le_mul_right cfg.blk hby
          rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; omega⟩
        σ'.cell (global3DAddr cfg.H cfg.T "Delta" bz.val bx.val row.val) =
          floatCell .fp32 (some (Finset.univ.sum fun d : Fin cfg.D =>
            oTensor (bz, bx, row, d, ⟨⟩) * doTensor (bz, bx, row, d, ⟨⟩)))) ∧
      (∀ p : Addr, p ∉ (cfg.deltaGlobalTile bz bx by_).cells → p.space = .global 0 →
        σ'.cell p = σ.cell p) := by
  let ag := cfg.agent bz bx by_
  have hclear_pre : FillOk ag (cfg.accReg bz bx by_)
      (MemCell.of (cfg.accReg bz bx by_).dtype (BlockState.defaultCarrier (cfg.accReg bz bx by_).dtype)) := by
    refine ⟨rfl, rfl, ?_⟩
    simp [ag, PrepConfig.agent, PrepConfig.accReg, PrepConfig.frag2D, dense2D,
      ViewName.visible_iff_accessible, Accessible, Agent.within, Agent.cta?]
  obtain ⟨σ0, h0⟩ : ∃ σ0, (clearContract ag (cfg.accReg bz bx by_)).run σ = some σ0 :=
    ⟨_, (clearContract ag (cfg.accReg bz bx by_)).run_eq_some_of_pre hclear_pre⟩
  -- Loop invariant over k ≤ dimBlocks
  have hloop : ∀ m (hm : m ≤ cfg.dimBlocks), ∃ σm,
      (List.range m).foldlM (fun s k => prepStep cfg bz bx by_ k s) σ0 = some σm ∧
      (∀ p : Addr, p.space = .global 0 → σm.cell p = σ.cell p) ∧
      (∀ (i j : Fin cfg.blk),
        σm.cell ((cfg.accReg bz bx by_).addrAt [i.val, j.val]) =
          floatCell .fp32 (some (Finset.univ.sum fun k : Fin m =>
            let row : Fin cfg.T := ⟨by_.val * cfg.blk + i.val, by
              have hby := by_.isLt; have hi := i.isLt
              have hmul : (by_.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk :=
                Nat.mul_le_mul_right cfg.blk hby
              rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; omega⟩
            let col : Fin cfg.D := ⟨k.val * cfg.blk + j.val, by
              have hk : k.val < cfg.dimBlocks := Nat.lt_of_lt_of_le k.isLt hm
              have hj := j.isLt
              have hmul : (k.val + 1) * cfg.blk ≤ cfg.dimBlocks * cfg.blk :=
                Nat.mul_le_mul_right cfg.blk hk
              rw [Nat.add_mul, Nat.one_mul, cfg.hDimDiv] at hmul; omega⟩
            oTensor (bz, bx, row, col, ⟨⟩) * doTensor (bz, bx, row, col, ⟨⟩)))) := by
    intro m hm
    induction m with
    | zero =>
      refine ⟨σ0, rfl, ?_, ?_⟩
      · intro p hp
        exact (clearContract_sound _ _).frame h0 (by
          intro hmem; have := Expr.Region.space_of_mem_cells hmem
          simp [PrepConfig.accReg, PrepConfig.frag2D, dense2D, hp] at this)
      · intro i j
        have hmem := mem_cells_dense2D (.fragment (cfg.cta bz bx by_)) "acc" 0 cfg.blk cfg.blk
          i.val j.val .fp32 i.isLt j.isLt
        have hcl := clearContract_read ag h0 hmem
        simpa [PrepConfig.accReg, PrepConfig.frag2D, floatCell, BlockState.defaultCarrier] using hcl
    | succ m ih =>
      obtain ⟨σm, hfoldm, hglobm, haccm⟩ := ih (Nat.le_of_succ_le hm)
      have hcopy1_pre : copyAdmits ag (cfg.global4DTile "O" bz bx by_ m) (cfg.oReg bz bx by_) = true :=
        prep_copyAdmits_g2f cfg "O" bz bx by_ m "o"
      obtain ⟨σa, ha⟩ : ∃ σa, (copyContract .triv ag (cfg.global4DTile "O" bz bx by_ m)
          (cfg.oReg bz bx by_)).run σm = some σa :=
        ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre hcopy1_pre⟩
      have hcopy2_pre : copyAdmits ag (cfg.global4DTile "dO" bz bx by_ m) (cfg.doReg bz bx by_) = true :=
        prep_copyAdmits_g2f cfg "dO" bz bx by_ m "do"
      obtain ⟨σb, hb⟩ : ∃ σb, (copyContract .triv ag (cfg.global4DTile "dO" bz bx by_ m)
          (cfg.doReg bz bx by_)).run σa = some σb :=
        ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre hcopy2_pre⟩
      obtain ⟨σc, hc⟩ : ∃ σc, (prepMulAddContract cfg bz bx by_).run σb = some σc :=
        ⟨_, (prepMulAddContract cfg bz bx by_).run_eq_some_of_pre trivial⟩
      have hstep : prepStep cfg bz bx by_ m σm = some σc := by
        simp [prepStep, ag, ha, hb, hc]
      refine ⟨σc, ?_, ?_, ?_⟩
      · rw [List.range_succ, List.foldlM_append, hfoldm]
        simp [hstep]
      · intro p hp
        have h1 : σc.cell p = σb.cell p := write_frame_not_mem (by unfold prepMulAddContract at hc; exact hc) (by
          intro hmem; have := Expr.Region.space_of_mem_cells hmem
          simp [PrepConfig.accReg, PrepConfig.frag2D, dense2D, hp] at this)
        have h2 : σb.cell p = σa.cell p := copy_frame_not_mem .triv _ hb (by
          intro hmem; have := Expr.Region.space_of_mem_cells hmem
          simp [PrepConfig.doReg, PrepConfig.frag2D, dense2D, hp] at this)
        have h3 : σa.cell p = σm.cell p := copy_frame_not_mem .triv _ ha (by
          intro hmem; have := Expr.Region.space_of_mem_cells hmem
          simp [PrepConfig.oReg, PrepConfig.frag2D, dense2D, hp] at this)
        exact h1.trans (h2.trans (h3.trans (hglobm p hp)))
      · intro i j
        have hrowLt : by_.val * cfg.blk + i.val < cfg.T := by
          have hby := by_.isLt; have hi := i.isLt
          have hmul : (by_.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk :=
            Nat.mul_le_mul_right cfg.blk hby
          rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; omega
        have hcolLt : m * cfg.blk + j.val < cfg.D := by
          have := j.isLt
          have hmul : (m + 1) * cfg.blk ≤ cfg.dimBlocks * cfg.blk :=
            Nat.mul_le_mul_right cfg.blk hm
          rw [Nat.add_mul, Nat.one_mul, cfg.hDimDiv] at hmul; omega
        let row : Fin cfg.T := ⟨by_.val * cfg.blk + i.val, hrowLt⟩
        let col : Fin cfg.D := ⟨m * cfg.blk + j.val, hcolLt⟩
        -- Address match for O and dO global sub-tile
        have haddrO : (cfg.global4DTile "O" bz bx by_ m).addrAt [i.val, j.val] =
            global4DAddr cfg.H cfg.T cfg.D "O" bz.val bx.val row.val col.val := by
          simp only [PrepConfig.global4DTile, addrAt_strided2D, global4DAddr, row, col]
          congr 1; ring
        have haddrDO : (cfg.global4DTile "dO" bz bx by_ m).addrAt [i.val, j.val] =
            global4DAddr cfg.H cfg.T cfg.D "dO" bz.val bx.val row.val col.val := by
          simp only [PrepConfig.global4DTile, addrAt_strided2D, global4DAddr, row, col]
          congr 1; ring
        -- Read o[i, j] in σb
        have ho_a : σa.cell ((cfg.oReg bz bx by_).addrAt [i.val, j.val]) =
            floatCell .fp16 (some (oTensor (bz, bx, row, col, ⟨⟩))) := by
          have hs := strided2D_select (.global 0) "O"
            (((bz.val * cfg.H + bx.val) * cfg.T + by_.val * cfg.blk) * cfg.D + m * cfg.blk)
            cfg.blk cfg.blk cfg.D i.val j.val .fp16 i.isLt j.isLt
          have hd := dense2D_select (.fragment (cfg.cta bz bx by_)) "o" 0 cfg.blk cfg.blk
            i.val j.val .fp16 i.isLt j.isLt
          have hcellm : σm.cell ((cfg.global4DTile "O" bz bx by_ m).addrAt [i.val, j.val]) =
              floatCell .fp16 (some (oTensor (bz, bx, row, col, ⟨⟩))) := by
            rw [haddrO, hglobm _ rfl]; exact hO bz bx row col
          have hrd := copyContract_read .triv ag (src := cfg.global4DTile "O" bz bx by_ m)
            (dst := cfg.oReg bz bx by_) rfl (Or.inl rfl) ha hs hd (by dsimp only; rw [← PrepConfig.global4DTile, hcellm]; rfl)
          exact hrd.trans hcellm
        have ho_b : σb.cell ((cfg.oReg bz bx by_).addrAt [i.val, j.val]) =
            floatCell .fp16 (some (oTensor (bz, bx, row, col, ⟨⟩))) := by
          have hfr : σb.cell ((cfg.oReg bz bx by_).addrAt [i.val, j.val]) =
              σa.cell ((cfg.oReg bz bx by_).addrAt [i.val, j.val]) :=
            copy_frame_not_mem .triv _ hb (dense2D_not_mem_of_ne (Or.inr (by simp [PrepConfig.oReg, PrepConfig.frag2D, dense2D, Expr.Region.addrAt])))
          exact hfr.trans ho_a
        -- Read do[i, j] in σb
        have hdo_b : σb.cell ((cfg.doReg bz bx by_).addrAt [i.val, j.val]) =
            floatCell .fp16 (some (doTensor (bz, bx, row, col, ⟨⟩))) := by
          have hs := strided2D_select (.global 0) "dO"
            (((bz.val * cfg.H + bx.val) * cfg.T + by_.val * cfg.blk) * cfg.D + m * cfg.blk)
            cfg.blk cfg.blk cfg.D i.val j.val .fp16 i.isLt j.isLt
          have hd := dense2D_select (.fragment (cfg.cta bz bx by_)) "do" 0 cfg.blk cfg.blk
            i.val j.val .fp16 i.isLt j.isLt
          have hcell_a : σa.cell ((cfg.global4DTile "dO" bz bx by_ m).addrAt [i.val, j.val]) =
              floatCell .fp16 (some (doTensor (bz, bx, row, col, ⟨⟩))) := by
            have hfr : σa.cell ((cfg.global4DTile "dO" bz bx by_ m).addrAt [i.val, j.val]) =
                σm.cell ((cfg.global4DTile "dO" bz bx by_ m).addrAt [i.val, j.val]) :=
              copy_frame_not_mem .triv _ ha (dense2D_not_mem_of_ne (Or.inl (by simp [PrepConfig.global4DTile, addrAt_strided2D])))
            rw [hfr, haddrDO, hglobm _ rfl]; exact hDO bz bx row col
          have hrd := copyContract_read .triv ag (src := cfg.global4DTile "dO" bz bx by_ m)
            (dst := cfg.doReg bz bx by_) rfl (Or.inl rfl) hb hs hd (by dsimp only; rw [← PrepConfig.global4DTile, hcell_a]; rfl)
          exact hrd.trans hcell_a
        -- Read acc[i, j] in σb (unchanged from σm)
        have hacc_b : σb.cell ((cfg.accReg bz bx by_).addrAt [i.val, j.val]) =
            σm.cell ((cfg.accReg bz bx by_).addrAt [i.val, j.val]) := by
          have h1 : σb.cell ((cfg.accReg bz bx by_).addrAt [i.val, j.val]) =
              σa.cell ((cfg.accReg bz bx by_).addrAt [i.val, j.val]) :=
            copy_frame_not_mem .triv _ hb (dense2D_not_mem_of_ne (Or.inr (by simp [PrepConfig.accReg, PrepConfig.frag2D, dense2D, Expr.Region.addrAt])))
          have h2 : σa.cell ((cfg.accReg bz bx by_).addrAt [i.val, j.val]) =
              σm.cell ((cfg.accReg bz bx by_).addrAt [i.val, j.val]) :=
            copy_frame_not_mem .triv _ ha (dense2D_not_mem_of_ne (Or.inr (by simp [PrepConfig.accReg, PrepConfig.frag2D, dense2D, Expr.Region.addrAt])))
          exact h1.trans h2
        -- Now evaluate prepMulAddContract at [i, j]
        obtain ⟨_, hceq⟩ := writeContract_run (by unfold prepMulAddContract at hc; exact hc)
        have hmem : (cfg.accReg bz bx by_).addrAt [i.val, j.val] ∈ (cfg.accReg bz bx by_).cells :=
          mem_cells_dense2D (.fragment (cfg.cta bz bx by_)) "acc" 0 cfg.blk cfg.blk
            i.val j.val .fp32 i.isLt j.isLt
        rw [hceq, overlay_cell_of_mem σb _ hmem]
        have hpi : pointIndex? (cfg.accReg bz bx by_) ((cfg.accReg bz bx by_).addrAt [i.val, j.val]) =
            some [i.val, j.val] :=
          pointIndex?_dense2D (.fragment (cfg.cta bz bx by_)) "acc" 0 cfg.blk cfg.blk i.val j.val .fp32 i.isLt j.isLt
        rw [hpi]
        dsimp only
        rw [hacc_b, haccm i j, ho_b, hdo_b, readFloat_floatCell, readFloat_floatCell,
          readFloat_floatCell]
        rw [Fin.sum_univ_castSucc]
        rfl
  obtain ⟨σL, hL, hglobL, haccL⟩ := hloop cfg.dimBlocks (le_refl _)
  obtain ⟨σR, hR⟩ : ∃ σR, (reduceContract .sum ag (cfg.accReg bz bx by_)
      (cfg.deltaReg bz bx by_) 1 true).run σL = some σR :=
    ⟨_, (reduceContract .sum ag _ _ 1 true).run_eq_some_of_pre (prep_reduceOk cfg bz bx by_)⟩
  obtain ⟨σ', hF⟩ : ∃ σ', (copyContract .triv ag (cfg.deltaReg bz bx by_)
      (cfg.deltaGlobalTile bz bx by_)).run σR = some σ' :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (prep_copyAdmits_delta2g cfg bz bx by_)⟩
  have hrun : runPrepCTA cfg bz bx by_ σ = some σ' := by
    simp [runPrepCTA, ag, h0, hL, hR, hF]
  refine ⟨σ', hrun, ?_, prep_cta_preserves_global_except cfg bz bx by_ hrun⟩
  intro i
  let row : Fin cfg.T := ⟨by_.val * cfg.blk + i.val, by
    have hby := by_.isLt; have hi := i.isLt
    have hmul : (by_.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk :=
      Nat.mul_le_mul_right cfg.blk hby
    rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; omega⟩
  -- Read deltaReg[i] in σR
  have hmemI : [i.val] ∈ Expr.indices (cfg.deltaReg bz bx by_).extents :=
    Expr.mem_indices.2 (by simp [PrepConfig.deltaReg, PrepConfig.frag1D, dense1D,
      Expr.Region.extents, Expr.inBounds, i.isLt])
  have hred := reduceContract_read .sum ag hR hmemI
  have hred_val : σR.cell ((cfg.deltaReg bz bx by_).addrAt [i.val]) =
      floatCell .fp32 (some (Finset.univ.sum fun d : Fin cfg.D =>
        oTensor (bz, bx, row, d, ⟨⟩) * doTensor (bz, bx, row, d, ⟨⟩))) := by
    rw [show (cfg.deltaReg bz bx by_).addrAt [i.val] = (cfg.deltaReg bz bx by_).pointAddr [i.val] by rfl,
      hred]
    let g : Nat → ℝ := fun j =>
      if hj : j < cfg.blk then
        Finset.univ.sum fun k : Fin cfg.dimBlocks =>
          oTensor (bz, bx, row, ⟨k.val * cfg.blk + j, by
            have hk := k.isLt
            have hmul : (k.val + 1) * cfg.blk ≤ cfg.dimBlocks * cfg.blk :=
              Nat.mul_le_mul_right cfg.blk hk
            rw [Nat.add_mul, Nat.one_mul, cfg.hDimDiv] at hmul; omega⟩, ⟨⟩) *
          doTensor (bz, bx, row, ⟨k.val * cfg.blk + j, by
            have hk := k.isLt
            have hmul : (k.val + 1) * cfg.blk ≤ cfg.dimBlocks * cfg.blk :=
              Nat.mul_le_mul_right cfg.blk hk
            rw [Nat.add_mul, Nat.one_mul, cfg.hDimDiv] at hmul; omega⟩, ⟨⟩)
      else 0
    have hmap : (List.range cfg.blk).map (fun j =>
        readFloat .fp32 (σL.cell ((cfg.accReg bz bx by_).pointAddr
          (reduceSrcIdx (cfg.accReg bz bx by_) (cfg.deltaReg bz bx by_) 1 [i.val] j)))) =
        (List.range cfg.blk).map (fun j => (some (g j) : WithBot ℝ)) := by
      apply List.map_congr_left
      intro j hj
      have hjLt : j < cfg.blk := List.mem_range.1 hj
      simp only [reduceSrcIdx, PrepConfig.deltaReg, PrepConfig.accReg, PrepConfig.frag1D,
        PrepConfig.frag2D, dense1D, dense2D, List.length_cons, List.length_nil,
        Nat.lt_add_one, ↓reduceIte, List.insertIdx_succ_cons, List.insertIdx_zero]
      have hcell := haccL i ⟨j, hjLt⟩
      change readFloat .fp32 (σL.cell ((cfg.accReg bz bx by_).addrAt [i.val, j])) = _
      rw [hcell, readFloat_floatCell]
      simp only [g, dif_pos hjLt]
      rfl
    have hvalEq : reduceValue .sum (cfg.accReg bz bx by_) (cfg.deltaReg bz bx by_) 1 true σL.cell [i.val] =
        floatCell .fp32 (ReduceKind.sum.fold ((List.range cfg.blk).map (fun j =>
          readFloat .fp32 (σL.cell ((cfg.accReg bz bx by_).pointAddr
            (reduceSrcIdx (cfg.accReg bz bx by_) (cfg.deltaReg bz bx by_) 1 [i.val] j)))))) := by
      unfold reduceValue reduceInputs
      have hExt : (cfg.accReg bz bx by_).extents.getD 1 0 = cfg.blk := rfl
      have hDtA : (floatDType? (cfg.accReg bz bx by_).dtype).getD .real = .fp32 := rfl
      have hDtD : (floatDType? (cfg.deltaReg bz bx by_).dtype).getD .real = .fp32 := rfl
      simp only [hExt, hDtA, hDtD, ↓reduceIte]
    rw [hvalEq, hmap]
    have hfold := reduceKind_sum_fold_range cfg.hBlk g
    refine congrArg (floatCell .fp32) (hfold.trans (congrArg (some : ℝ → WithBot ℝ) ?_))
    simp only [g, Fin.is_lt, ↓reduceDIte]
    rw [Finset.sum_comm]
    -- Reindex Fin dimBlocks × Fin blk ↔ Fin D via cfg.hDimDiv
    let e : Fin cfg.dimBlocks × Fin cfg.blk ≃ Fin cfg.D :=
      (finProdFinEquiv.trans (finCongr cfg.hDimDiv))
    have hsum : (Finset.univ.sum fun d : Fin cfg.D =>
        oTensor (bz, bx, row, d, ⟨⟩) * doTensor (bz, bx, row, d, ⟨⟩)) =
        Finset.univ.sum fun p : Fin cfg.dimBlocks × Fin cfg.blk =>
          oTensor (bz, bx, row, e p, ⟨⟩) * doTensor (bz, bx, row, e p, ⟨⟩) :=
      (Equiv.sum_comp e fun d : Fin cfg.D =>
        oTensor (bz, bx, row, d, ⟨⟩) * doTensor (bz, bx, row, d, ⟨⟩)).symm
    rw [hsum, Fintype.sum_prod_type]
    apply Finset.sum_congr rfl; intro k _
    apply Finset.sum_congr rfl; intro j _
    have hev : (e (k, j)).val = k.val * cfg.blk + j.val := by
      simp [e, finProdFinEquiv]; ring
    have hfin : (⟨k.val * cfg.blk + j.val, by
        have hk := k.isLt
        have hmul : (k.val + 1) * cfg.blk ≤ cfg.dimBlocks * cfg.blk :=
          Nat.mul_le_mul_right cfg.blk hk
        rw [Nat.add_mul, Nat.one_mul, cfg.hDimDiv] at hmul; have := j.isLt; omega⟩ : Fin cfg.D) =
        e (k, j) := Fin.ext hev.symm
    rw [hfin]
  -- Copy deltaReg → Delta global tile
  have hcopy := copy_read_store_idx ag (sf := .fp32) (df := .fp32) rfl rfl rfl hF
    (idx := [i.val]) (by simp [PrepConfig.deltaReg, PrepConfig.frag1D, dense1D, Expr.Region.extents, Expr.inBounds, i.isLt])
    (by simp [PrepConfig.deltaGlobalTile, dense1D, Expr.Region.extents, Expr.inBounds, i.isLt])
  have haddr : (cfg.deltaGlobalTile bz bx by_).addrAt [i.val] =
      global3DAddr cfg.H cfg.T "Delta" bz.val bx.val row.val := by
    simp only [PrepConfig.deltaGlobalTile, addrAt_dense1D, global3DAddr, row]
    congr 1; omega
  dsimp only
  rw [← haddr, hcopy, hred_val, readFloat_floatCell]; rfl

/-- Disjointness of global `Delta` tiles written by distinct `flashattn_bwd_preprocess` CTAs. -/
private theorem prep_deltaTile_disjoint (cfg : PrepConfig)
    {bz1 bz2 : Fin cfg.B} {bx1 bx2 : Fin cfg.H} {by1 by2 : Fin cfg.seqBlocks}
    (hne : (bz1, bx1, by1) ≠ (bz2, bx2, by2)) :
    ∀ p ∈ (cfg.deltaGlobalTile bz1 bx1 by1).cells,
      p ∉ (cfg.deltaGlobalTile bz2 bx2 by2).cells := by
  intro p hp1 hp2
  obtain ⟨idx1, h1, rfl⟩ := (mem_cells_iff_idx _ _).1 hp1
  obtain ⟨idx2, h2, heq⟩ := (mem_cells_iff_idx _ _).1 hp2
  rcases idx1 with _ | ⟨i1, _ | _⟩ <;> simp [PrepConfig.deltaGlobalTile, dense1D,
    Expr.Region.extents, Expr.inBounds] at h1
  rcases idx2 with _ | ⟨i2, _ | _⟩ <;> simp [PrepConfig.deltaGlobalTile, dense1D,
    Expr.Region.extents, Expr.inBounds] at h2
  simp only [PrepConfig.deltaGlobalTile, addrAt_dense1D] at heq
  have hoff : (bz1.val * cfg.H + bx1.val) * cfg.T + (by1.val * cfg.blk + i1) =
      (bz2.val * cfg.H + bx2.val) * cfg.T + (by2.val * cfg.blk + i2) := by
    have h0 := congrArg Addr.offset heq; dsimp at h0; omega
  have hr1 : by1.val * cfg.blk + i1 < cfg.T := by
    have hmul : (by1.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk := Nat.mul_le_mul_right cfg.blk by1.isLt
    rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; omega
  have hr2 : by2.val * cfg.blk + i2 < cfg.T := by
    have hmul : (by2.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk := Nat.mul_le_mul_right cfg.blk by2.isLt
    rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; omega
  obtain ⟨hbh, hlin⟩ := nat_mul_add_inj hr1 hr2 hoff
  obtain ⟨hbz, hbx⟩ := nat_mul_add_inj bx1.isLt bx2.isLt hbh
  obtain ⟨hby, _⟩ := nat_mul_add_inj h1 h2 hlin
  exact hne (by ext <;> assumption)

/-- **Stage 1 Whole-Grid Correctness (`flashattn_bwd_preprocess`):**
Under any `Nodup` covering CTA schedule, `runPrepGrid` completes, writes exact `.fp32`
`Delta[b, h, s] = ∑_d O[b, h, s, d] * dO[b, h, s, d]`, and preserves every global cell outside `"Delta"`. -/
theorem prep_grid_correct (cfg : PrepConfig)
    (oTensor doTensor : Tensor cfg.B cfg.H cfg.T cfg.D)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks, p ∈ sched)
    (σ : DistState)
    (hO : Tensor4DLoaded "O" .fp16 σ oTensor) (hDO : Tensor4DLoaded "dO" .fp16 σ doTensor) :
    ∃ σFinal, runPrepGrid cfg sched σ = some σFinal ∧
      Tensor3DLoaded "Delta" .fp32 σFinal (fun (b, h, s, _) =>
        Finset.univ.sum fun d : Fin cfg.D =>
          oTensor (b, h, s, d, ⟨⟩) * doTensor (b, h, s, d, ⟨⟩)) ∧
      (∀ p : Addr, p.space = .global 0 → p.region ≠ ⟨"Delta"⟩ → σFinal.cell p = σ.cell p) := by
  suffices hsub : ∀ (L : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks)), L.Nodup →
      ∃ σL, runPrepGrid cfg L σ = some σL ∧
        (∀ p ∈ L, ∀ (i : Fin cfg.blk),
          let row : Fin cfg.T := ⟨p.2.2.val * cfg.blk + i.val, by
            have hby := p.2.2.isLt; have hi := i.isLt
            have hmul : (p.2.2.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk :=
              Nat.mul_le_mul_right cfg.blk hby
            rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; omega⟩
          σL.cell (global3DAddr cfg.H cfg.T "Delta" p.1.val p.2.1.val row.val) =
            floatCell .fp32 (some (Finset.univ.sum fun d : Fin cfg.D =>
              oTensor (p.1, p.2.1, row, d, ⟨⟩) * doTensor (p.1, p.2.1, row, d, ⟨⟩)))) ∧
        (∀ p : Addr, p.space = .global 0 → p.region ≠ ⟨"Delta"⟩ → σL.cell p = σ.cell p) by
    obtain ⟨σFinal, hrun, hout, hframe⟩ := hsub sched hnd
    refine ⟨σFinal, hrun, ?_, hframe⟩
    intro b h s
    have hbyLt : s.val / cfg.blk < cfg.seqBlocks := by
      have hs : s.val < cfg.blk * cfg.seqBlocks := by
        rw [Nat.mul_comm, cfg.hSeqDiv]; exact s.isLt
      exact Nat.div_lt_of_lt_mul hs
    let by_ : Fin cfg.seqBlocks := ⟨s.val / cfg.blk, hbyLt⟩
    let i : Fin cfg.blk := ⟨s.val % cfg.blk, Nat.mod_lt _ cfg.hBlk⟩
    have hrow : by_.val * cfg.blk + i.val = s.val := by
      simpa [by_, i, Nat.mul_comm] using Nat.div_add_mod s.val cfg.blk
    have hres := hout (b, h, by_) (hcov (b, h, by_)) i
    have hfin : (⟨by_.val * cfg.blk + i.val, by omega⟩ : Fin cfg.T) = s := Fin.ext hrow
    dsimp only at hres
    simpa [hfin, hrow] using hres
  intro L hLnd
  induction L using List.reverseRecOn with
  | nil =>
    exact ⟨σ, rfl, fun _ h => by simp at h, fun _ _ _ => rfl⟩
  | append_singleton L c ih =>
    have hLnd' : L.Nodup := (List.nodup_append.1 hLnd).1
    have hnotmem : c ∉ L := fun hc => (List.nodup_append.1 hLnd).2.2 c hc c (by simp) rfl
    obtain ⟨σL, hrunL, houtL, hframeL⟩ := ih hLnd'
    have hOL : Tensor4DLoaded "O" .fp16 σL oTensor := fun b h s d =>
      (hframeL _ rfl (by simp [global4DAddr])).trans (hO b h s d)
    have hDOL : Tensor4DLoaded "dO" .fp16 σL doTensor := fun b h s d =>
      (hframeL _ rfl (by simp [global4DAddr])).trans (hDO b h s d)
    obtain ⟨σ', hrunC, houtC, hframeC⟩ := prep_cta_correct cfg c.1 c.2.1 c.2.2 oTensor doTensor σL hOL hDOL
    refine ⟨σ', ?_, ?_, ?_⟩
    · unfold runPrepGrid at hrunL ⊢
      rw [List.foldlM_append, hrunL]
      simpa using hrunC
    · intro p hp i
      rcases List.mem_append.1 hp with hpL | hpC
      · have hne : p ≠ c := fun h => hnotmem (h ▸ hpL)
        have hmemP : global3DAddr cfg.H cfg.T "Delta" p.1.val p.2.1.val (p.2.2.val * cfg.blk + i.val) ∈
            (cfg.deltaGlobalTile p.1 p.2.1 p.2.2).cells := by
          rw [mem_cells_iff_idx]
          refine ⟨[i.val], by simp [PrepConfig.deltaGlobalTile, dense1D,
            Expr.Region.extents, Expr.inBounds, i.isLt], ?_⟩
          simp only [PrepConfig.deltaGlobalTile, addrAt_dense1D, global3DAddr]
          congr 1; omega
        have hnotC := prep_deltaTile_disjoint cfg hne _ hmemP
        exact (hframeC _ hnotC rfl).trans (houtL p hpL i)
      · have hpc : p = c := List.mem_singleton.1 hpC
        subst hpc
        exact houtC i
    · intro p hsp hreg
      have hnotC : p ∉ (cfg.deltaGlobalTile c.1 c.2.1 c.2.2).cells :=
        dense1D_not_mem_of_ne (Or.inr hreg)
      exact (hframeC p hnotC hsp).trans (hframeL p hsp hreg)

/-! ### 6. Stage 2: `flashattn_bwd` (Main Backward Kernel) -/

/-- Launch and tiling geometry for `flashattn_bwd` (`seq_len = T`, exact tile divisibility). -/
structure BwdConfig where
  B : Nat
  H : Nat
  T : Nat
  D : Nat
  blockM : Nat
  blockN : Nat
  kvBlocks : Nat
  qBlocks : Nat
  hB : 0 < B
  hH : 0 < H
  hT : 0 < T
  hD : 0 < D
  hBM : 0 < blockM
  hBN : 0 < blockN
  hKVDiv : kvBlocks * blockM = T
  hQDiv : qBlocks * blockN = T

namespace BwdConfig

/-- Backward causal loop start `loop_st = (by * block_M) // block_N` (upstream line 208). -/
def causalLoopStart (cfg : BwdConfig) (by_ : Fin cfg.kvBlocks) : Nat :=
  (by_.val * cfg.blockM) / cfg.blockN

/-- Effective loop start: `causalLoopStart` when `isCausal = true`, else `0`. -/
def loopStart (cfg : BwdConfig) (isCausal : Bool) (by_ : Fin cfg.kvBlocks) : Nat :=
  if isCausal then cfg.causalLoopStart by_ else 0

/-- List of query-block indices `[loopStart, qBlocks)` executed by KV CTA `by_`. -/
def loopRange (cfg : BwdConfig) (isCausal : Bool) (by_ : Fin cfg.kvBlocks) : List Nat :=
  (List.range (cfg.qBlocks - cfg.loopStart isCausal by_)).map (· + cfg.loopStart isCausal by_)

/-- **Backward Causal Block-Skip Invariant:**
For every skipped query tile `k < causalLoopStart by_`, every query index `q = k * blockN + j`
is strictly less than every key index `key = by_ * blockM + i`, so `causal` visibility is `false`. -/
theorem causal_bwd_loop_start_skip (cfg : BwdConfig) (by_ : Fin cfg.kvBlocks)
    {k j i : Nat} (hk : k < cfg.causalLoopStart by_) (hj : j < cfg.blockN) :
    k * cfg.blockN + j < by_.val * cfg.blockM + i := by
  have h1 : (k + 1) * cfg.blockN ≤ cfg.causalLoopStart by_ * cfg.blockN :=
    Nat.mul_le_mul_right cfg.blockN hk
  have h2 : cfg.causalLoopStart by_ * cfg.blockN ≤ by_.val * cfg.blockM := by
    unfold causalLoopStart
    simpa [Nat.mul_comm] using Nat.mul_div_le (by_.val * cfg.blockM) cfg.blockN
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

theorem causalLoopStart_le_qBlocks (cfg : BwdConfig) (by_ : Fin cfg.kvBlocks) :
    cfg.causalLoopStart by_ ≤ cfg.qBlocks := by
  unfold causalLoopStart
  have hlt : by_.val * cfg.blockM < cfg.blockN * cfg.qBlocks := by
    have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
      Nat.mul_le_mul_right cfg.blockM by_.isLt
    have h1 : by_.val * cfg.blockM + cfg.blockM ≤ cfg.T := by
      rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; exact hmul
    have h2 : cfg.T = cfg.blockN * cfg.qBlocks := by rw [← cfg.hQDiv, Nat.mul_comm]
    have hbm := cfg.hBM
    omega
  exact Nat.le_of_lt (Nat.div_lt_of_lt_mul hlt)

def cta (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) : Cta :=
  ⟨0, [bz.val, bx.val, by_.val]⟩

def agent (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) : Agent :=
  .cta (cfg.cta bz bx by_)

-- Shared CTA buffers (9)
def kShared (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.shared (cfg.cta bz bx by_)) "K_shared" 0 cfg.blockM cfg.D .fp16
def vShared (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.shared (cfg.cta bz bx by_)) "V_shared" 0 cfg.blockM cfg.D .fp16
def qShared (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.shared (cfg.cta bz bx by_)) "q" 0 cfg.blockN cfg.D .fp16
def doShared (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.shared (cfg.cta bz bx by_)) "do" 0 cfg.blockN cfg.D .fp16
def lseShared (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense1D (.shared (cfg.cta bz bx by_)) "lse_shared" 0 cfg.blockN .fp32
def deltaShared (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense1D (.shared (cfg.cta bz bx by_)) "delta" 0 cfg.blockN .fp32
def dsTShared (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.shared (cfg.cta bz bx by_)) "dsT_shared" 0 cfg.blockM cfg.blockN .fp16
def dvShared (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.shared (cfg.cta bz bx by_)) "dv_shared" 0 cfg.blockM cfg.D .fp16
def dkShared (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.shared (cfg.cta bz bx by_)) "dk_shared" 0 cfg.blockM cfg.D .fp16

-- Fragment CTA buffers (7)
def qkT (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.fragment (cfg.cta bz bx by_)) "qkT" 0 cfg.blockM cfg.blockN .fp32
def dsT (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.fragment (cfg.cta bz bx by_)) "dsT" 0 cfg.blockM cfg.blockN .fp32
def qkTCast (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.fragment (cfg.cta bz bx by_)) "qkT_cast" 0 cfg.blockM cfg.blockN .fp16
def dsTCast (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.fragment (cfg.cta bz bx by_)) "dsT_cast" 0 cfg.blockM cfg.blockN .fp16
def dvFrag (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.fragment (cfg.cta bz bx by_)) "dv" 0 cfg.blockM cfg.D .fp32
def dkFrag (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.fragment (cfg.cta bz bx by_)) "dk" 0 cfg.blockM cfg.D .fp32
def dqFrag (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :=
  dense2D (.fragment (cfg.cta bz bx by_)) "dq" 0 cfg.blockN cfg.D .fp32

-- Global tiles
def kvGlobalTile (cfg : BwdConfig) (nm : String) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.kvBlocks) : Expr.Region :=
  dense2D (.global 0) nm
    (((bz.val * cfg.H + bx.val) * cfg.T + by_.val * cfg.blockM) * cfg.D)
    cfg.blockM cfg.D .fp16

def qGlobalTile (cfg : BwdConfig) (nm : String) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (k : Nat) : Expr.Region :=
  dense2D (.global 0) nm
    (((bz.val * cfg.H + bx.val) * cfg.T + k * cfg.blockN) * cfg.D)
    cfg.blockN cfg.D .fp16

def vecGlobalTile (cfg : BwdConfig) (nm : String) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (k : Nat) : Expr.Region :=
  dense1D (.global 0) nm
    ((bz.val * cfg.H + bx.val) * cfg.T + k * cfg.blockN)
    cfg.blockN .fp32

end BwdConfig

/-- `T.Parallel(block_M, block_N): qkT[i, j] = T.exp2(qkT[i, j] * scale - lse_shared[j])`
(upstream line 216), via frozen A5.5 `writeContract`. -/
def bwdExp2Contract (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.kvBlocks) : Contract :=
  let ag := cfg.agent bz bx by_
  let qkR := cfg.qkT bz bx by_
  let lseR := cfg.lseShared bz bx by_
  writeContract ag True (qkR.cells ∪ lseR.cells) qkR.cells fun f p =>
    match pointIndex? qkR p with
    | some [i, j] =>
      let s := readFloat .fp32 (f (qkR.addrAt [i, j]))
      let l := readFloat .fp32 (f (lseR.addrAt [j]))
      floatCell .fp32 (lift₂ (fun sv lv =>
        Real.exp ((sv * log2Scale cfg.D - lv) * Real.log 2)) s l)
    | _ => f p

/-- `T.Parallel(block_M, block_N): qkT[i, j] = T.if_then_else(by * block_M + i <= k * block_N + j, qkT[i, j], 0)`
(upstream line 219), via frozen A5.5 `writeContract`. -/
def bwdCausalMaskContract (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.kvBlocks) (k : Nat) : Contract :=
  let ag := cfg.agent bz bx by_
  let qkR := cfg.qkT bz bx by_
  writeContract ag True qkR.cells qkR.cells fun f p =>
    match pointIndex? qkR p with
    | some [i, j] =>
      if by_.val * cfg.blockM + i ≤ k * cfg.blockN + j then
        f (qkR.addrAt [i, j])
      else
        floatCell .fp32 (some 0)
    | _ => f p

/-- `T.Parallel(block_M, block_N): dsT_cast[i, j] = qkT[i, j] * (dsT[i, j] - delta[j]) * sm_scale`
(upstream line 231), via frozen A5.5 `writeContract`. -/
def bwdDsTCastContract (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.kvBlocks) : Contract :=
  let ag := cfg.agent bz bx by_
  let qkR := cfg.qkT bz bx by_
  let dsR := cfg.dsT bz bx by_
  let delR := cfg.deltaShared bz bx by_
  let dstR := cfg.dsTCast bz bx by_
  writeContract ag True (qkR.cells ∪ dsR.cells ∪ delR.cells) dstR.cells fun f p =>
    match pointIndex? dstR p with
    | some [i, j] =>
      let pv := readFloat .fp32 (f (qkR.addrAt [i, j]))
      let dpv := readFloat .fp32 (f (dsR.addrAt [i, j]))
      let dv := readFloat .fp32 (f (delR.addrAt [j]))
      floatCell .fp16 (lift₂ (fun pval diff => pval * diff * defaultScale cfg.D)
        pv (lift₂ (· - ·) dpv dv))
    | _ => f p

/-- `T.Parallel(block_N, dim): T.atomic_add(dQ[bz, bx, k * block_N + i, j], dq[i, j])`
(upstream line 238), emitting signed A5.6 `atomicRMW .add` events. -/
def emitBwdAtomicAddDQ (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H)
    (by_ : Fin cfg.kvBlocks) (k : Nat) (σ : DistState) : Option (List Emission) :=
  let ag := cfg.agent bz bx by_
  let dqR := cfg.dqFrag bz bx by_
  (Expr.indices [cfg.blockN, cfg.D]).mapM fun idx =>
    let i := idx.headD 0
    let j := (idx.drop 1).headD 0
    let val := σ.cell (dqR.addrAt [i, j])
    atomicRMW .add ag (global4DAddr cfg.H cfg.T cfg.D "dQ" bz.val bx.val (k * cfg.blockN + i) j)
      val none

/-- One `k`-iteration of `flashattn_bwd`'s `T.Pipelined` loop (upstream lines 211–238),
returning the updated CTA state and the signed A5.6 `atomicRMW .add` emissions for `dQ`. -/
def runBwdLoopStep (cfg : BwdConfig) (isCausal : Bool)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) (k : Nat)
    (σ : DistState) : Option (DistState × List Emission) := do
  let ag := cfg.agent bz bx by_
  let σ1 ← (copyContract .triv ag (cfg.qGlobalTile "Q" bz bx k) (cfg.qShared bz bx by_)).run σ
  let σ2 ← (clearContract ag (cfg.qkT bz bx by_)).run σ1
  let σ3 ← (gemmContract supportConservative ag
      (cfg.kShared bz bx by_) (cfg.qShared bz bx by_) (cfg.qkT bz bx by_)
      [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] [cfg.blockM, cfg.blockN]
      false true false).run σ2
  let σ4 ← (copyContract .triv ag (cfg.vecGlobalTile "lse" bz bx k) (cfg.lseShared bz bx by_)).run σ3
  let σ5 ← (bwdExp2Contract cfg bz bx by_).run σ4
  let σ6 ← if isCausal then (bwdCausalMaskContract cfg bz bx by_ k).run σ5 else pure σ5
  let σ7 ← (copyContract .triv ag (cfg.qGlobalTile "dO" bz bx k) (cfg.doShared bz bx by_)).run σ6
  let σ8 ← (clearContract ag (cfg.dsT bz bx by_)).run σ7
  let σ9 ← (gemmContract supportConservative ag
      (cfg.vShared bz bx by_) (cfg.doShared bz bx by_) (cfg.dsT bz bx by_)
      [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] [cfg.blockM, cfg.blockN]
      false true false).run σ8
  let σ10 ← (copyContract .triv ag (cfg.qkT bz bx by_) (cfg.qkTCast bz bx by_)).run σ9
  let σ11 ← (gemmContract supportConservative ag
      (cfg.qkTCast bz bx by_) (cfg.doShared bz bx by_) (cfg.dvFrag bz bx by_)
      [cfg.blockM, cfg.blockN] [cfg.blockN, cfg.D] [cfg.blockM, cfg.D]
      false false false).run σ10
  let σ12 ← (copyContract .triv ag (cfg.vecGlobalTile "Delta" bz bx k) (cfg.deltaShared bz bx by_)).run σ11
  let σ13 ← (bwdDsTCastContract cfg bz bx by_).run σ12
  let σ14 ← (gemmContract supportConservative ag
      (cfg.dsTCast bz bx by_) (cfg.qShared bz bx by_) (cfg.dkFrag bz bx by_)
      [cfg.blockM, cfg.blockN] [cfg.blockN, cfg.D] [cfg.blockM, cfg.D]
      false false false).run σ13
  let σ15 ← (copyContract .triv ag (cfg.dsTCast bz bx by_) (cfg.dsTShared bz bx by_)).run σ14
  let σ16 ← (clearContract ag (cfg.dqFrag bz bx by_)).run σ15
  let σ17 ← (gemmContract supportConservative ag
      (cfg.dsTShared bz bx by_) (cfg.kShared bz bx by_) (cfg.dqFrag bz bx by_)
      [cfg.blockM, cfg.blockN] [cfg.blockM, cfg.D] [cfg.blockN, cfg.D]
      true false false).run σ16
  let es ← emitBwdAtomicAddDQ cfg bz bx by_ k σ17
  pure (σ17, es)

/-- Complete CTA execution of `flashattn_bwd` (upstream lines 199–243):
erases `T.annotate_layout`, copies `K`/`V` to shared, clears `dv`/`dk`, runs the `T.Pipelined`
loop collecting signed A5.6 `atomicRMW .add` emissions for `dQ`, and writes `dV`/`dK` back to global. -/
def runBwdCTA (cfg : BwdConfig) (isCausal : Bool)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks)
    (σ : DistState) : Option (DistState × List Emission) := do
  let ag := cfg.agent bz bx by_
  let σ1 ← (copyContract .triv ag (cfg.kvGlobalTile "K" bz bx by_) (cfg.kShared bz bx by_)).run σ
  let σ2 ← (copyContract .triv ag (cfg.kvGlobalTile "V" bz bx by_) (cfg.vShared bz bx by_)).run σ1
  let σ3 ← (clearContract ag (cfg.dvFrag bz bx by_)).run σ2
  let σ4 ← (clearContract ag (cfg.dkFrag bz bx by_)).run σ3
  let (σL, es) ← (cfg.loopRange isCausal by_).foldlM
    (fun (acc : DistState × List Emission) k => do
      let (s', es') ← runBwdLoopStep cfg isCausal bz bx by_ k acc.1
      pure (s', acc.2 ++ es'))
    (σ4, [])
  let σ5 ← (copyContract .triv ag (cfg.dvFrag bz bx by_) (cfg.dvShared bz bx by_)).run σL
  let σ6 ← (copyContract .triv ag (cfg.dkFrag bz bx by_) (cfg.dkShared bz bx by_)).run σ5
  let σ7 ← (copyContract .triv ag (cfg.dvShared bz bx by_) (cfg.kvGlobalTile "dV" bz bx by_)).run σ6
  let σ8 ← (copyContract .triv ag (cfg.dkShared bz bx by_) (cfg.kvGlobalTile "dK" bz bx by_)).run σ7
  pure (σ8, es)

/-- Whole-grid execution of `flashattn_bwd` over an arbitrary CTA schedule, applying each CTA's
signed A5.6 `atomicRMW .add` emissions to `dQ` (and returning the full collected emission trace). -/
def runBwdGrid (cfg : BwdConfig) (isCausal : Bool)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (σ : DistState) : Option (DistState × List Emission) :=
  sched.foldlM
    (fun (acc : DistState × List Emission) ⟨bz, bx, by_⟩ => do
      let (s1, es1) ← runBwdCTA cfg isCausal bz bx by_ acc.1
      pure (applyEmissions es1 s1, acc.2 ++ es1))
    (σ, [])

/-! ### Admissibility & Soundness Helpers for `flashattn_bwd` -/

private theorem bwd_copyAdmits_dense2D (ag : Agent) (c : Cta) (ha : ag.cta? = some c)
    (sp1 sp2 : Space) (hsp1 : copySpace c sp1 = true) (hsp2 : copySpace c sp2 = true)
    (nm1 nm2 : String) (off1 off2 M N : Nat) (dt1 dt2 : TileDType)
    (hdt : copyDTypes (dense2D sp1 nm1 off1 M N dt1) (dense2D sp2 nm2 off2 M N dt2) = true)
    (hdisj : sp1 ≠ sp2 ∨ nm1 ≠ nm2) :
    copyAdmits ag (dense2D sp1 nm1 off1 M N dt1) (dense2D sp2 nm2 off2 M N dt2) = true := by
  unfold copyAdmits
  have hdis := all_not_contains_of_disjoint
    (r1 := dense2D sp1 nm1 off1 M N dt1) (r2 := dense2D sp2 nm2 off2 M N dt2)
    (addrs_disjoint_of_space_or_region (by
      rcases hdisj with h | h
      · exact Or.inl h
      · exact Or.inr (by intro heq; exact h (congrArg (fun r => r.name) heq))))
  have hnd := copyIndices_nodup_of_addrs_nodup (dense2D sp2 nm2 off2 M N dt2)
    (dense2D_addrs_nodup _ _ _ _ _ _)
  have hlay : ((dense2D sp1 nm1 off1 M N dt1).layout == (dense2D sp2 nm2 off2 M N dt2).layout) = true := by
    simp [dense2D, Expr.Region.layout, BEq.beq, List.beq]
  rw [ha, hdt, hdis, decide_eq_true hnd, hlay]
  simp [hsp1, hsp2, dense2D, Expr.Region.extents]

private theorem bwd_copyAdmits_dense1D (ag : Agent) (c : Cta) (ha : ag.cta? = some c)
    (sp1 sp2 : Space) (hsp1 : copySpace c sp1 = true) (hsp2 : copySpace c sp2 = true)
    (nm1 nm2 : String) (off1 off2 M : Nat) (dt1 dt2 : TileDType)
    (hdt : copyDTypes (dense1D sp1 nm1 off1 M dt1) (dense1D sp2 nm2 off2 M dt2) = true)
    (hdisj : sp1 ≠ sp2 ∨ nm1 ≠ nm2) :
    copyAdmits ag (dense1D sp1 nm1 off1 M dt1) (dense1D sp2 nm2 off2 M dt2) = true := by
  unfold copyAdmits
  have hdis := all_not_contains_of_disjoint
    (r1 := dense1D sp1 nm1 off1 M dt1) (r2 := dense1D sp2 nm2 off2 M dt2)
    (addrs_disjoint_of_space_or_region (by
      rcases hdisj with h | h
      · exact Or.inl h
      · exact Or.inr (by intro heq; exact h (congrArg (fun r => r.name) heq))))
  have hnd := copyIndices_nodup_of_addrs_nodup (dense1D sp2 nm2 off2 M dt2)
    (dense1D_addrs_nodup _ _ _ _ _)
  have hlay : ((dense1D sp1 nm1 off1 M dt1).layout == (dense1D sp2 nm2 off2 M dt2).layout) = true := by
    simp [dense1D, Expr.Region.layout, BEq.beq, List.beq]
  rw [ha, hdt, hdis, decide_eq_true hnd, hlay]
  simp [hsp1, hsp2, dense1D, Expr.Region.extents]

private theorem bwd_gemmAdmits_ss (c : Cta) (nmA nmB nmC : String)
    (a0 a1 b0 b1 m n : Nat) (transA transB : Bool)
    (hdim : (if transA then a1 else a0) = m ∧
      (if transA then a0 else a1) = (if transB then b1 else b0) ∧
      (if transB then b0 else b1) = n) :
    gemmAdmits supportConservative (.cta c)
      (dense2D (.shared c) nmA 0 a0 a1 .fp16)
      (dense2D (.shared c) nmB 0 b0 b1 .fp16)
      (dense2D (.fragment c) nmC 0 m n .fp32)
      [a0, a1] [b0, b1] [m, n] transA transB = true := by
  unfold gemmAdmits
  have hdisA := all_not_contains_of_disjoint
    (r1 := dense2D (.fragment c) nmC 0 m n .fp32)
    (r2 := dense2D (.shared c) nmA 0 a0 a1 .fp16)
    (addrs_disjoint_of_space_or_region (Or.inl (by simp [dense2D])))
  have hdisB := all_not_contains_of_disjoint
    (r1 := dense2D (.fragment c) nmC 0 m n .fp32)
    (r2 := dense2D (.shared c) nmB 0 b0 b1 .fp16)
    (addrs_disjoint_of_space_or_region (Or.inl (by simp [dense2D])))
  have hdisAB : (dense2D (.fragment c) nmC 0 m n .fp32).addrs.all
      (fun p => !(dense2D (.shared c) nmA 0 a0 a1 .fp16).addrs.contains p &&
                !(dense2D (.shared c) nmB 0 b0 b1 .fp16).addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    rw [Bool.and_eq_true]
    exact ⟨List.all_eq_true.1 hdisA p hp, List.all_eq_true.1 hdisB p hp⟩
  have hnd := dense2D_addrs_nodup (.fragment c) nmC 0 m n .fp32
  have hdims : (gemmDims? (dense2D (.shared c) nmA 0 a0 a1 .fp16)
      (dense2D (.shared c) nmB 0 b0 b1 .fp16)
      (dense2D (.fragment c) nmC 0 m n .fp32) transA transB).isSome = true := by
    simp [gemmDims?, dense2D, Expr.Region.extents, hdim.1, hdim.2.1, hdim.2.2]
  have hfullC := dense2D_isFull (.fragment c) nmC m n .fp32
  rw [hdisAB, hdims, decide_eq_true hnd, hfullC]
  simp [supportConservative, sharedSpace, fragmentSpace, tileSpace, ownTile, gemmDTypes,
    dense2D, Agent.cta?]

private theorem bwd_gemmAdmits_rs (c : Cta) (nmA nmB nmC : String)
    (m k n : Nat) (hnmAC : nmC ≠ nmA) :
    gemmAdmits supportConservative (.cta c)
      (dense2D (.fragment c) nmA 0 m k .fp16)
      (dense2D (.shared c) nmB 0 k n .fp16)
      (dense2D (.fragment c) nmC 0 m n .fp32)
      [m, k] [k, n] [m, n] false false = true := by
  unfold gemmAdmits
  have hdisA := all_not_contains_of_disjoint
    (r1 := dense2D (.fragment c) nmC 0 m n .fp32)
    (r2 := dense2D (.fragment c) nmA 0 m k .fp16)
    (addrs_disjoint_of_space_or_region (Or.inr (by intro h; exact hnmAC (congrArg (fun r => r.name) h))))
  have hdisB := all_not_contains_of_disjoint
    (r1 := dense2D (.fragment c) nmC 0 m n .fp32)
    (r2 := dense2D (.shared c) nmB 0 k n .fp16)
    (addrs_disjoint_of_space_or_region (Or.inl (by simp [dense2D])))
  have hdisAB : (dense2D (.fragment c) nmC 0 m n .fp32).addrs.all
      (fun p => !(dense2D (.fragment c) nmA 0 m k .fp16).addrs.contains p &&
                !(dense2D (.shared c) nmB 0 k n .fp16).addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    rw [Bool.and_eq_true]
    exact ⟨List.all_eq_true.1 hdisA p hp, List.all_eq_true.1 hdisB p hp⟩
  have hnd := dense2D_addrs_nodup (.fragment c) nmC 0 m n .fp32
  have hdims : (gemmDims? (dense2D (.fragment c) nmA 0 m k .fp16)
      (dense2D (.shared c) nmB 0 k n .fp16)
      (dense2D (.fragment c) nmC 0 m n .fp32) false false).isSome = true := by
    simp [gemmDims?, dense2D, Expr.Region.extents]
  have hfullA := dense2D_isFull (.fragment c) nmA m k .fp16
  have hfullC := dense2D_isFull (.fragment c) nmC m n .fp32
  rw [hdisAB, hdims, decide_eq_true hnd, hfullA, hfullC]
  simp [supportConservative, sharedSpace, fragmentSpace, tileSpace, ownTile, gemmDTypes,
    dense2D, Agent.cta?]

/-! ### Helper Predicates & Values for `flashattn_bwd` -/

/-- Generic backward value formulas parameterized by `isCausal`, `lseNat`, and `deltaFn`
(instantiated at `deltaFn = rowCorrectionMasked` for exact `attentionBackwardReal4DCausal`,
at `isCausal = false` for the non-causal negative control, and at `deltaFn = 0` for the
missing-`Delta` negative control). -/
def bwdPVal {B H T D : Nat} (isCausal : Bool) (q k : Tensor B H T D)
    (lseNat : TileIndex [B, H, T] → ℝ) (b : Fin B) (h : Fin H) (qIdx kIdx : Fin T) : ℝ :=
  probabilityMasked (bwdVisible isCausal) (sliceBH q b h) (sliceBH k b h)
    (sliceBHLSE lseNat b h) (defaultScale D) qIdx kIdx

def bwdDSVal {B H T D : Nat} (isCausal : Bool) (q k v dO : Tensor B H T D)
    (lseNat deltaFn : TileIndex [B, H, T] → ℝ) (b : Fin B) (h : Fin H) (qIdx kIdx : Fin T) : ℝ :=
  bwdPVal isCausal q k lseNat b h qIdx kIdx *
    (dP (sliceBH v b h) (sliceBH dO b h) qIdx kIdx - deltaFn (b, h, qIdx, ⟨⟩))

/-- Loaded inputs predicate for `flashattn_bwd` (all 6 input global tensors at exact dtypes). -/
def BwdInputsLoaded (cfg : BwdConfig) (σ : DistState)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseNat deltaFn : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ) : Prop :=
  Tensor4DLoaded "Q" .fp16 σ q ∧
  Tensor4DLoaded "K" .fp16 σ k ∧
  Tensor4DLoaded "V" .fp16 σ v ∧
  Tensor4DLoaded "dO" .fp16 σ dO ∧
  Tensor3DLoaded "lse" .fp32 σ (lseBase2 lseNat) ∧
  Tensor3DLoaded "Delta" .fp32 σ deltaFn

/-- Key single-iteration proof of `runBwdLoopStep`:
executes all 17 A5.2/A5.3/A5.5 contracts + A5.6 `atomicRMW .add` emission generation, updates
`dv` and `dk` by exact block sums, preserves `K_shared`, `V_shared`, and all global cells, and
emits exact `.fp32` `atomicRMW .add` events for `dQ` on query block `k`. -/
private theorem bwd_loopStep_correct (cfg : BwdConfig) (isCausal : Bool)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseNat deltaFn : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ)
    (kBlk : Fin cfg.qBlocks) (σ : DistState)
    (hIn : BwdInputsLoaded cfg σ q k v dO lseNat deltaFn)
    (hKS : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      let keyIdx : Fin cfg.T := ⟨by_.val * cfg.blockM + i.val, by
        have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
          Nat.mul_le_mul_right cfg.blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
      σ.cell ((cfg.kShared bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp16 (some (k (bz, bx, keyIdx, d, ⟨⟩))))
    (hVS : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      let keyIdx : Fin cfg.T := ⟨by_.val * cfg.blockM + i.val, by
        have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
          Nat.mul_le_mul_right cfg.blockM by_.isLt
        rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
      σ.cell ((cfg.vShared bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp16 (some (v (bz, bx, keyIdx, d, ⟨⟩))))
    (dvPrev dkPrev : Fin cfg.blockM → Fin cfg.D → ℝ)
    (hDV : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ.cell ((cfg.dvFrag bz bx by_).addrAt [i.val, d.val]) = floatCell .fp32 (some (dvPrev i d)))
    (hDK : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) = floatCell .fp32 (some (dkPrev i d))) :
    ∃ σ' es, runBwdLoopStep cfg isCausal bz bx by_ kBlk.val σ = some (σ', es) ∧
      (∀ p : Addr, p.space = .global 0 → σ'.cell p = σ.cell p) ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
        σ'.cell ((cfg.kShared bz bx by_).addrAt [i.val, d.val]) =
          σ.cell ((cfg.kShared bz bx by_).addrAt [i.val, d.val])) ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
        σ'.cell ((cfg.vShared bz bx by_).addrAt [i.val, d.val]) =
          σ.cell ((cfg.vShared bz bx by_).addrAt [i.val, d.val])) ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
        let keyIdx : Fin cfg.T := ⟨by_.val * cfg.blockM + i.val, by
          have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
            Nat.mul_le_mul_right cfg.blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
        σ'.cell ((cfg.dvFrag bz bx by_).addrAt [i.val, d.val]) =
          floatCell .fp32 (some (dvPrev i d + Finset.univ.sum fun j : Fin cfg.blockN =>
            let qIdx : Fin cfg.T := ⟨kBlk.val * cfg.blockN + j.val, by
              have hmul : (kBlk.val + 1) * cfg.blockN ≤ cfg.qBlocks * cfg.blockN :=
                Nat.mul_le_mul_right cfg.blockN kBlk.isLt
              rw [Nat.add_mul, Nat.one_mul, cfg.hQDiv] at hmul; have := j.isLt; omega⟩
            bwdPVal isCausal q k lseNat bz bx qIdx keyIdx * dO (bz, bx, qIdx, d, ⟨⟩)))) ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
        let keyIdx : Fin cfg.T := ⟨by_.val * cfg.blockM + i.val, by
          have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
            Nat.mul_le_mul_right cfg.blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
        σ'.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) =
          floatCell .fp32 (some (dkPrev i d + Finset.univ.sum fun j : Fin cfg.blockN =>
            let qIdx : Fin cfg.T := ⟨kBlk.val * cfg.blockN + j.val, by
              have hmul : (kBlk.val + 1) * cfg.blockN ≤ cfg.qBlocks * cfg.blockN :=
                Nat.mul_le_mul_right cfg.blockN kBlk.isLt
              rw [Nat.add_mul, Nat.one_mul, cfg.hQDiv] at hmul; have := j.isLt; omega⟩
            (bwdDSVal isCausal q k v dO lseNat deltaFn bz bx qIdx keyIdx * defaultScale cfg.D) *
              q (bz, bx, qIdx, d, ⟨⟩)))) ∧
      (∀ e ∈ es, IsFp32AtomicAdd e) ∧
      (∀ e ∈ es, match e.event with
        | .access .update p _ => p.space = .global 0 ∧ p.region = ⟨"dQ"⟩
        | _ => False) ∧
      (∀ (b' : Fin cfg.B) (h' : Fin cfg.H) (s' : Fin cfg.T) (d' : Fin cfg.D),
        (es.map (atomicAddPayloadAt (global4DAddr cfg.H cfg.T cfg.D "dQ" b'.val h'.val s'.val d'.val))).sum =
          if b' = bz ∧ h' = bx ∧ kBlk.val * cfg.blockN ≤ s'.val ∧ s'.val < (kBlk.val + 1) * cfg.blockN then
            defaultScale cfg.D * Finset.univ.sum fun i : Fin cfg.blockM =>
              let keyIdx : Fin cfg.T := ⟨by_.val * cfg.blockM + i.val, by
                have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
                  Nat.mul_le_mul_right cfg.blockM by_.isLt
                rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
              bwdDSVal isCausal q k v dO lseNat deltaFn bz bx s' keyIdx *
                k (bz, bx, keyIdx, d', ⟨⟩)
          else 0) := by
  let c := cfg.cta bz bx by_
  let ag := cfg.agent bz bx by_
  have hQIn := hIn.1
  have hDOIn := hIn.2.2.2.1
  have hLSEIn := hIn.2.2.2.2.1
  have hDelIn := hIn.2.2.2.2.2
  have hKeyLt : ∀ i : Fin cfg.blockM, by_.val * cfg.blockM + i.val < cfg.T := fun i => by
    have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
      Nat.mul_le_mul_right cfg.blockM by_.isLt
    rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega
  have hQLt : ∀ j : Fin cfg.blockN, kBlk.val * cfg.blockN + j.val < cfg.T := fun j => by
    have hmul : (kBlk.val + 1) * cfg.blockN ≤ cfg.qBlocks * cfg.blockN :=
      Nat.mul_le_mul_right cfg.blockN kBlk.isLt
    rw [Nat.add_mul, Nat.one_mul, cfg.hQDiv] at hmul; have := j.isLt; omega
  -- Step 1: copy Q → q
  obtain ⟨σ1, h1⟩ : ∃ s, (copyContract .triv ag (cfg.qGlobalTile "Q" bz bx kBlk.val)
      (cfg.qShared bz bx by_)).run σ = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.global 0) (.shared c) (by simp [copySpace, c, BwdConfig.cta]) (by simp [copySpace]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, dense2D]) (Or.inl (by simp)))⟩
  -- Step 2: clear qkT
  obtain ⟨σ2, h2⟩ : ∃ s, (clearContract ag (cfg.qkT bz bx by_)).run σ1 = some s :=
    ⟨_, (clearContract ag _).run_eq_some_of_pre ⟨rfl, rfl, by
      simp [ag, BwdConfig.agent, BwdConfig.qkT, dense2D, ViewName.visible_iff_accessible, Accessible, Agent.within, Agent.cta?]⟩⟩
  -- Step 3: gemm(K_shared, q, qkT, transB=true)
  obtain ⟨σ3, h3⟩ : ∃ s, (gemmContract supportConservative ag
      (cfg.kShared bz bx by_) (cfg.qShared bz bx by_) (cfg.qkT bz bx by_)
      [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] [cfg.blockM, cfg.blockN] false true false).run σ2 = some s :=
    ⟨_, (gemmContract supportConservative ag _ _ _ _ _ _ _ _ _).run_eq_some_of_pre
      (bwd_gemmAdmits_ss c "K_shared" "q" "qkT" cfg.blockM cfg.D cfg.blockN cfg.D cfg.blockM cfg.blockN
        false true ⟨rfl, rfl, rfl⟩)⟩
  -- Step 4: copy lse → lse_shared
  obtain ⟨σ4, h4⟩ : ∃ s, (copyContract .triv ag (cfg.vecGlobalTile "lse" bz bx kBlk.val)
      (cfg.lseShared bz bx by_)).run σ3 = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense1D ag c rfl
      (.global 0) (.shared c) (by simp [copySpace, c, BwdConfig.cta]) (by simp [copySpace]) _ _ _ _ _ _ _
      (by simp [copyDTypes, dense1D]) (Or.inl (by simp)))⟩
  -- Step 5: exp2 on qkT
  obtain ⟨σ5, h5⟩ : ∃ s, (bwdExp2Contract cfg bz bx by_).run σ4 = some s :=
    ⟨_, (bwdExp2Contract cfg bz bx by_).run_eq_some_of_pre trivial⟩
  -- Step 6: optional causal mask on qkT
  obtain ⟨σ6, h6⟩ : ∃ s, (if isCausal then (bwdCausalMaskContract cfg bz bx by_ kBlk.val).run σ5
      else pure σ5) = some s := by
    by_cases hc : isCausal
    · simp only [hc, ↓reduceIte]
      exact ⟨_, (bwdCausalMaskContract cfg bz bx by_ kBlk.val).run_eq_some_of_pre trivial⟩
    · simp [hc]
  -- Step 7: copy dO → do
  obtain ⟨σ7, h7⟩ : ∃ s, (copyContract .triv ag (cfg.qGlobalTile "dO" bz bx kBlk.val)
      (cfg.doShared bz bx by_)).run σ6 = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.global 0) (.shared c) (by simp [copySpace, c, BwdConfig.cta]) (by simp [copySpace]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, dense2D]) (Or.inl (by simp)))⟩
  -- Step 8: clear dsT
  obtain ⟨σ8, h8⟩ : ∃ s, (clearContract ag (cfg.dsT bz bx by_)).run σ7 = some s :=
    ⟨_, (clearContract ag _).run_eq_some_of_pre ⟨rfl, rfl, by
      simp [ag, BwdConfig.agent, BwdConfig.dsT, dense2D, ViewName.visible_iff_accessible, Accessible, Agent.within, Agent.cta?]⟩⟩
  -- Step 9: gemm(V_shared, do, dsT, transB=true)
  obtain ⟨σ9, h9⟩ : ∃ s, (gemmContract supportConservative ag
      (cfg.vShared bz bx by_) (cfg.doShared bz bx by_) (cfg.dsT bz bx by_)
      [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] [cfg.blockM, cfg.blockN] false true false).run σ8 = some s :=
    ⟨_, (gemmContract supportConservative ag _ _ _ _ _ _ _ _ _).run_eq_some_of_pre
      (bwd_gemmAdmits_ss c "V_shared" "do" "dsT" cfg.blockM cfg.D cfg.blockN cfg.D cfg.blockM cfg.blockN
        false true ⟨rfl, rfl, rfl⟩)⟩
  -- Step 10: copy qkT → qkT_cast
  obtain ⟨σ10, h10⟩ : ∃ s, (copyContract .triv ag (cfg.qkT bz bx by_) (cfg.qkTCast bz bx by_)).run σ9 = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.fragment c) (.fragment c) (by simp [copySpace]) (by simp [copySpace]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, castDType, dense2D]) (Or.inr (by decide)))⟩
  -- Step 11: gemm(qkT_cast, do, dv)
  obtain ⟨σ11, h11⟩ : ∃ s, (gemmContract supportConservative ag
      (cfg.qkTCast bz bx by_) (cfg.doShared bz bx by_) (cfg.dvFrag bz bx by_)
      [cfg.blockM, cfg.blockN] [cfg.blockN, cfg.D] [cfg.blockM, cfg.D] false false false).run σ10 = some s :=
    ⟨_, (gemmContract supportConservative ag _ _ _ _ _ _ _ _ _).run_eq_some_of_pre
      (bwd_gemmAdmits_rs c "qkT_cast" "do" "dv" cfg.blockM cfg.blockN cfg.D (by decide))⟩
  -- Step 12: copy Delta → delta
  obtain ⟨σ12, h12⟩ : ∃ s, (copyContract .triv ag (cfg.vecGlobalTile "Delta" bz bx kBlk.val)
      (cfg.deltaShared bz bx by_)).run σ11 = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense1D ag c rfl
      (.global 0) (.shared c) (by simp [copySpace, c, BwdConfig.cta]) (by simp [copySpace]) _ _ _ _ _ _ _
      (by simp [copyDTypes, dense1D]) (Or.inl (by simp)))⟩
  -- Step 13: dsT_cast = qkT * (dsT - delta) * sm_scale
  obtain ⟨σ13, h13⟩ : ∃ s, (bwdDsTCastContract cfg bz bx by_).run σ12 = some s :=
    ⟨_, (bwdDsTCastContract cfg bz bx by_).run_eq_some_of_pre trivial⟩
  -- Step 14: gemm(dsT_cast, q, dk)
  obtain ⟨σ14, h14⟩ : ∃ s, (gemmContract supportConservative ag
      (cfg.dsTCast bz bx by_) (cfg.qShared bz bx by_) (cfg.dkFrag bz bx by_)
      [cfg.blockM, cfg.blockN] [cfg.blockN, cfg.D] [cfg.blockM, cfg.D] false false false).run σ13 = some s :=
    ⟨_, (gemmContract supportConservative ag _ _ _ _ _ _ _ _ _).run_eq_some_of_pre
      (bwd_gemmAdmits_rs c "dsT_cast" "q" "dk" cfg.blockM cfg.blockN cfg.D (by decide))⟩
  -- Step 15: copy dsT_cast → dsT_shared
  obtain ⟨σ15, h15⟩ : ∃ s, (copyContract .triv ag (cfg.dsTCast bz bx by_) (cfg.dsTShared bz bx by_)).run σ14 = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.fragment c) (.shared c) (by simp [copySpace]) (by simp [copySpace]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, dense2D]) (Or.inl (by simp)))⟩
  -- Step 16: clear dq
  obtain ⟨σ16, h16⟩ : ∃ s, (clearContract ag (cfg.dqFrag bz bx by_)).run σ15 = some s :=
    ⟨_, (clearContract ag _).run_eq_some_of_pre ⟨rfl, rfl, by
      simp [ag, BwdConfig.agent, BwdConfig.dqFrag, dense2D, ViewName.visible_iff_accessible, Accessible, Agent.within, Agent.cta?]⟩⟩
  -- Step 17: gemm(dsT_shared, K_shared, dq, transA=true)
  obtain ⟨σ17, h17⟩ : ∃ s, (gemmContract supportConservative ag
      (cfg.dsTShared bz bx by_) (cfg.kShared bz bx by_) (cfg.dqFrag bz bx by_)
      [cfg.blockM, cfg.blockN] [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] true false false).run σ16 = some s :=
    ⟨_, (gemmContract supportConservative ag _ _ _ _ _ _ _ _ _).run_eq_some_of_pre
      (bwd_gemmAdmits_ss c "dsT_shared" "K_shared" "dq" cfg.blockM cfg.blockN cfg.blockM cfg.D
        cfg.blockN cfg.D true false ⟨rfl, rfl, rfl⟩)⟩
  -- Frame helper across all 17 steps for any cell not in the written CTA buffer
  have hFr6 : ∀ p, p ∉ (cfg.qkT bz bx by_).cells → σ6.cell p = σ5.cell p := by
    intro p hp; by_cases hc : isCausal
    · simp only [hc, ↓reduceIte] at h6
      exact write_frame_not_mem (by unfold bwdCausalMaskContract at h6; exact h6) hp
    · simp only [hc, Bool.false_eq_true, ↓reduceIte, pure, Option.some.injEq] at h6; rw [← h6]
  have hGlob : ∀ p : Addr, p.space = .global 0 →
      σ1.cell p = σ.cell p ∧ σ2.cell p = σ.cell p ∧ σ3.cell p = σ.cell p ∧
      σ4.cell p = σ.cell p ∧ σ5.cell p = σ.cell p ∧ σ6.cell p = σ.cell p ∧
      σ7.cell p = σ.cell p ∧ σ8.cell p = σ.cell p ∧ σ9.cell p = σ.cell p ∧
      σ10.cell p = σ.cell p ∧ σ11.cell p = σ.cell p ∧ σ12.cell p = σ.cell p ∧
      σ13.cell p = σ.cell p ∧ σ14.cell p = σ.cell p ∧ σ15.cell p = σ.cell p ∧
      σ16.cell p = σ.cell p ∧ σ17.cell p = σ.cell p := by
    intro p hp
    have f1 : σ1.cell p = σ.cell p := copy_frame_not_mem .triv _ h1 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f2 : σ2.cell p = σ1.cell p := (clearContract_sound _ _).frame h2 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f3 : σ3.cell p = σ2.cell p := gemm_frame_not_mem _ _ h3 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f4 : σ4.cell p = σ3.cell p := copy_frame_not_mem .triv _ h4 (dense1D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f5 : σ5.cell p = σ4.cell p := write_frame_not_mem (by unfold bwdExp2Contract at h5; exact h5) (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f6 : σ6.cell p = σ5.cell p := hFr6 p (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f7 : σ7.cell p = σ6.cell p := copy_frame_not_mem .triv _ h7 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f8 : σ8.cell p = σ7.cell p := (clearContract_sound _ _).frame h8 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f9 : σ9.cell p = σ8.cell p := gemm_frame_not_mem _ _ h9 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f10 : σ10.cell p = σ9.cell p := copy_frame_not_mem .triv _ h10 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f11 : σ11.cell p = σ10.cell p := gemm_frame_not_mem _ _ h11 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f12 : σ12.cell p = σ11.cell p := copy_frame_not_mem .triv _ h12 (dense1D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f13 : σ13.cell p = σ12.cell p := write_frame_not_mem (by unfold bwdDsTCastContract at h13; exact h13) (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f14 : σ14.cell p = σ13.cell p := gemm_frame_not_mem _ _ h14 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f15 : σ15.cell p = σ14.cell p := copy_frame_not_mem .triv _ h15 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f16 : σ16.cell p = σ15.cell p := (clearContract_sound _ _).frame h16 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f17 : σ17.cell p = σ16.cell p := gemm_frame_not_mem _ _ h17 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    refine ⟨f1, f2.trans f1, f3.trans (f2.trans f1), f4.trans (f3.trans (f2.trans f1)),
      f5.trans (f4.trans (f3.trans (f2.trans f1))),
      f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))),
      f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1))))),
      f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))),
      f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1))))))),
      f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))))),
      f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1))))))))),
      f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))))))),
      f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1))))))))))),
      f14.trans (f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))))))))),
      f15.trans (f14.trans (f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1))))))))))))),
      f16.trans (f15.trans (f14.trans (f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))))))))))),
      f17.trans (f16.trans (f15.trans (f14.trans (f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))))))))))))⟩
  -- K_shared and V_shared are never written in steps 1..17
  have hKS_all : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      let p := (cfg.kShared bz bx by_).addrAt [i.val, d.val]
      σ2.cell p = σ.cell p ∧ σ16.cell p = σ.cell p ∧ σ17.cell p = σ.cell p := by
    intro i d
    let p := (cfg.kShared bz bx by_).addrAt [i.val, d.val]
    have hsp : p.space = .shared c := rfl
    have hrg : p.region = ⟨"K_shared"⟩ := rfl
    have f1 : σ1.cell p = σ.cell p := copy_frame_not_mem .triv _ h1 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f2 : σ2.cell p = σ1.cell p := (clearContract_sound _ _).frame h2 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f3 : σ3.cell p = σ2.cell p := gemm_frame_not_mem _ _ h3 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f4 : σ4.cell p = σ3.cell p := copy_frame_not_mem .triv _ h4 (dense1D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f5 : σ5.cell p = σ4.cell p := write_frame_not_mem (by unfold bwdExp2Contract at h5; exact h5) (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f6 : σ6.cell p = σ5.cell p := hFr6 p (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f7 : σ7.cell p = σ6.cell p := copy_frame_not_mem .triv _ h7 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f8 : σ8.cell p = σ7.cell p := (clearContract_sound _ _).frame h8 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f9 : σ9.cell p = σ8.cell p := gemm_frame_not_mem _ _ h9 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f10 : σ10.cell p = σ9.cell p := copy_frame_not_mem .triv _ h10 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f11 : σ11.cell p = σ10.cell p := gemm_frame_not_mem _ _ h11 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f12 : σ12.cell p = σ11.cell p := copy_frame_not_mem .triv _ h12 (dense1D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f13 : σ13.cell p = σ12.cell p := write_frame_not_mem (by unfold bwdDsTCastContract at h13; exact h13) (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f14 : σ14.cell p = σ13.cell p := gemm_frame_not_mem _ _ h14 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f15 : σ15.cell p = σ14.cell p := copy_frame_not_mem .triv _ h15 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f16 : σ16.cell p = σ15.cell p := (clearContract_sound _ _).frame h16 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f17 : σ17.cell p = σ16.cell p := gemm_frame_not_mem _ _ h17 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    refine ⟨f2.trans f1,
      f16.trans (f15.trans (f14.trans (f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))))))))))),
      f17.trans (f16.trans (f15.trans (f14.trans (f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))))))))))))⟩
  have hVS_all : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      let p := (cfg.vShared bz bx by_).addrAt [i.val, d.val]
      σ8.cell p = σ.cell p ∧ σ17.cell p = σ.cell p := by
    intro i d
    let p := (cfg.vShared bz bx by_).addrAt [i.val, d.val]
    have hsp : p.space = .shared c := rfl
    have hrg : p.region = ⟨"V_shared"⟩ := rfl
    have f1 : σ1.cell p = σ.cell p := copy_frame_not_mem .triv _ h1 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f2 : σ2.cell p = σ1.cell p := (clearContract_sound _ _).frame h2 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f3 : σ3.cell p = σ2.cell p := gemm_frame_not_mem _ _ h3 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f4 : σ4.cell p = σ3.cell p := copy_frame_not_mem .triv _ h4 (dense1D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f5 : σ5.cell p = σ4.cell p := write_frame_not_mem (by unfold bwdExp2Contract at h5; exact h5) (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f6 : σ6.cell p = σ5.cell p := hFr6 p (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f7 : σ7.cell p = σ6.cell p := copy_frame_not_mem .triv _ h7 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f8 : σ8.cell p = σ7.cell p := (clearContract_sound _ _).frame h8 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f9 : σ9.cell p = σ8.cell p := gemm_frame_not_mem _ _ h9 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f10 : σ10.cell p = σ9.cell p := copy_frame_not_mem .triv _ h10 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f11 : σ11.cell p = σ10.cell p := gemm_frame_not_mem _ _ h11 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f12 : σ12.cell p = σ11.cell p := copy_frame_not_mem .triv _ h12 (dense1D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f13 : σ13.cell p = σ12.cell p := write_frame_not_mem (by unfold bwdDsTCastContract at h13; exact h13) (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f14 : σ14.cell p = σ13.cell p := gemm_frame_not_mem _ _ h14 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f15 : σ15.cell p = σ14.cell p := copy_frame_not_mem .triv _ h15 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f16 : σ16.cell p = σ15.cell p := (clearContract_sound _ _).frame h16 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f17 : σ17.cell p = σ16.cell p := gemm_frame_not_mem _ _ h17 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    refine ⟨f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))),
      f17.trans (f16.trans (f15.trans (f14.trans (f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))))))))))))⟩
  -- Values of q[j, d] in σ1, σ2, σ13
  have hq_1 : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
      σ1.cell ((cfg.qShared bz bx by_).addrAt [j.val, d.val]) =
        floatCell .fp16 (some (q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := by
    intro j d
    have hrd := copy_read_store_idx ag (sf := .fp16) (df := .fp16) rfl rfl rfl h1
      (idx := [j.val, d.val])
      (by simp [BwdConfig.qGlobalTile, dense2D, Expr.Region.extents, Expr.inBounds, j.isLt, d.isLt])
      (by simp [BwdConfig.qShared, dense2D, Expr.Region.extents, Expr.inBounds, j.isLt, d.isLt])
    have haddr : (cfg.qGlobalTile "Q" bz bx kBlk.val).addrAt [j.val, d.val] =
        global4DAddr cfg.H cfg.T cfg.D "Q" bz.val bx.val (kBlk.val * cfg.blockN + j.val) d.val := by
      simp only [BwdConfig.qGlobalTile, addrAt_dense2D, global4DAddr]; congr 1; ring
    have hcell : σ.cell ((cfg.qGlobalTile "Q" bz bx kBlk.val).addrAt [j.val, d.val]) =
        floatCell .fp16 (some (q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := by
      rw [haddr]; exact hQIn bz bx ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ d
    rw [hrd, hcell, readFloat_floatCell]; rfl
  have hq_2 : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
      σ2.cell ((cfg.qShared bz bx by_).addrAt [j.val, d.val]) =
        floatCell .fp16 (some (q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := by
    intro j d
    exact ((clearContract_sound _ _).frame h2 (dense2D_not_mem_of_ne (Or.inl (by simp [BwdConfig.qShared, dense2D, Expr.Region.addrAt])))).trans (hq_1 j d)
  have hq_13 : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
      σ13.cell ((cfg.qShared bz bx by_).addrAt [j.val, d.val]) =
        floatCell .fp16 (some (q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := by
    intro j d
    let p := (cfg.qShared bz bx by_).addrAt [j.val, d.val]
    have hsp : p.space = .shared c := rfl
    have hrg : p.region = ⟨"q"⟩ := rfl
    have f3 : σ3.cell p = σ2.cell p := gemm_frame_not_mem _ _ h3 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f4 : σ4.cell p = σ3.cell p := copy_frame_not_mem .triv _ h4 (dense1D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f5 : σ5.cell p = σ4.cell p := write_frame_not_mem (by unfold bwdExp2Contract at h5; exact h5) (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f6 : σ6.cell p = σ5.cell p := hFr6 p (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f7 : σ7.cell p = σ6.cell p := copy_frame_not_mem .triv _ h7 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f8 : σ8.cell p = σ7.cell p := (clearContract_sound _ _).frame h8 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f9 : σ9.cell p = σ8.cell p := gemm_frame_not_mem _ _ h9 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f10 : σ10.cell p = σ9.cell p := copy_frame_not_mem .triv _ h10 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f11 : σ11.cell p = σ10.cell p := gemm_frame_not_mem _ _ h11 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f12 : σ12.cell p = σ11.cell p := copy_frame_not_mem .triv _ h12 (dense1D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f13 : σ13.cell p = σ12.cell p := write_frame_not_mem (by unfold bwdDsTCastContract at h13; exact h13) (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    exact (f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans f3)))))))))).trans (hq_2 j d)
  -- Value of qkT in σ3: K[keyIdx] · Q[qIdx]
  have hqkT_3 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      σ3.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) =
        floatCell .fp32 (some (Finset.univ.sum fun d : Fin cfg.D =>
          k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩) *
          q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := by
    intro i j
    have hdims : gemmDims? (cfg.kShared bz bx by_) (cfg.qShared bz bx by_) (cfg.qkT bz bx by_)
        false true = some (cfg.blockM, cfg.blockN, cfg.D) := by
      simp [gemmDims?, BwdConfig.kShared, BwdConfig.qShared, BwdConfig.qkT, dense2D, Expr.Region.extents]
    have hrd := gemmContract_read h3 hdims i.isLt j.isLt
    have hcl := clearContract_read ag h2 (p := (cfg.qkT bz bx by_).addrAt [i.val, j.val])
      (mem_cells_dense2D (.fragment c) "qkT" 0 cfg.blockM cfg.blockN i.val j.val .fp32 i.isLt j.isLt)
    have hzero : realValue (σ2.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val])) = some 0 := by
      rw [hcl]; rfl
    have hdot := gemmDot_eq_some_sum (cfg.kShared bz bx by_) (cfg.qShared bz bx by_) false true cfg.D i.val j.val σ2
      (fun d => if hd : d < cfg.D then k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, ⟨d, hd⟩, ⟨⟩) else 0)
      (fun d => if hd : d < cfg.D then q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, ⟨d, hd⟩, ⟨⟩) else 0)
      (fun d hd => by
        simp only [gemmA, Bool.false_eq_true, ↓reduceIte, dif_pos hd]
        rw [(hKS_all i ⟨d, hd⟩).1, hKS i ⟨d, hd⟩, realValue_floatCell])
      (fun d hd => by
        simp only [gemmB, ↓reduceIte, dif_pos hd]
        rw [hq_2 j ⟨d, hd⟩, realValue_floatCell])
    rw [hrd, hzero, hdot]
    simp only [Bool.false_eq_true, ↓reduceIte, Fin.is_lt, ↓reduceDIte]
    show accumCell .fp32 (some (0 + _)) = floatCell .fp32 (some _)
    simp only [accumCell, floatCell, zero_add]
    rfl
  -- Value of lse_shared in σ4
  have hlse_4 : ∀ (j : Fin cfg.blockN),
      σ4.cell ((cfg.lseShared bz bx by_).addrAt [j.val]) =
        floatCell .fp32 (some (lseBase2 lseNat (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, ⟨⟩))) := by
    intro j
    have hrd := copy_read_store_idx ag (sf := .fp32) (df := .fp32) rfl rfl rfl h4
      (idx := [j.val])
      (by simp [BwdConfig.vecGlobalTile, dense1D, Expr.Region.extents, Expr.inBounds, j.isLt])
      (by simp [BwdConfig.lseShared, dense1D, Expr.Region.extents, Expr.inBounds, j.isLt])
    have haddr : (cfg.vecGlobalTile "lse" bz bx kBlk.val).addrAt [j.val] =
        global3DAddr cfg.H cfg.T "lse" bz.val bx.val (kBlk.val * cfg.blockN + j.val) := by
      simp only [BwdConfig.vecGlobalTile, addrAt_dense1D, global3DAddr]; congr 1; omega
    have hcell : σ3.cell ((cfg.vecGlobalTile "lse" bz bx kBlk.val).addrAt [j.val]) =
        floatCell .fp32 (some (lseBase2 lseNat (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, ⟨⟩))) := by
      rw [(hGlob _ rfl).2.2.1, haddr]
      exact hLSEIn bz bx ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩
    rw [hrd, hcell, readFloat_floatCell]; rfl
  -- Value of qkT in σ5 (after exp2): probability Q K lseNat scale qIdx keyIdx
  have hqkT_5 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      σ5.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) =
        floatCell .fp32 (some (probability (sliceBH q bz bx) (sliceBH k bz bx)
          (sliceBHLSE lseNat bz bx) (defaultScale cfg.D)
          ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩)) := by
    intro i j
    obtain ⟨_, h5eq⟩ := writeContract_run (by unfold bwdExp2Contract at h5; exact h5)
    have hmem : (cfg.qkT bz bx by_).addrAt [i.val, j.val] ∈ (cfg.qkT bz bx by_).cells :=
      mem_cells_dense2D (.fragment c) "qkT" 0 cfg.blockM cfg.blockN i.val j.val .fp32 i.isLt j.isLt
    rw [h5eq, overlay_cell_of_mem σ4 _ hmem]
    have hpi : pointIndex? (cfg.qkT bz bx by_) ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) = some [i.val, j.val] :=
      pointIndex?_dense2D (.fragment c) "qkT" 0 cfg.blockM cfg.blockN i.val j.val .fp32 i.isLt j.isLt
    have hqk4 : σ4.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) =
        σ3.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) :=
      copy_frame_not_mem .triv _ h4 (dense1D_not_mem_of_ne (Or.inl (by simp [BwdConfig.qkT, dense2D, Expr.Region.addrAt])))
    rw [hpi]; dsimp only
    rw [hqk4, hqkT_3 i j, hlse_4 j, readFloat_floatCell, readFloat_floatCell]
    change floatCell .fp32 (some (Real.exp (((Finset.univ.sum fun d : Fin cfg.D =>
        k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩) *
        q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩)) * log2Scale cfg.D -
        lseNat (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, ⟨⟩) / Real.log 2) * Real.log 2))) = _
    rw [exp2_bwd_eq_exp]
    unfold probability scaledScore sliceBH sliceBHLSE
    have hdot : (Finset.univ.sum fun d : Fin cfg.D =>
        k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩) *
        q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩)) =
        Finset.univ.sum fun d : Fin cfg.D =>
          q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩) *
          k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩) := by
      apply Finset.sum_congr rfl; intro d _; ring
    rw [hdot]
  -- Value of qkT in σ6 (after optional causal mask): bwdPVal
  have hqkT_6 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      σ6.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) =
        floatCell .fp32 (some (bwdPVal isCausal q k lseNat bz bx
          ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩)) := by
    intro i j
    by_cases hc : isCausal
    · simp only [hc, ↓reduceIte] at h6 ⊢
      obtain ⟨_, h6eq⟩ := writeContract_run (by unfold bwdCausalMaskContract at h6; exact h6)
      have hmem : (cfg.qkT bz bx by_).addrAt [i.val, j.val] ∈ (cfg.qkT bz bx by_).cells :=
        mem_cells_dense2D (.fragment c) "qkT" 0 cfg.blockM cfg.blockN i.val j.val .fp32 i.isLt j.isLt
      rw [h6eq, overlay_cell_of_mem σ5 _ hmem]
      have hpi : pointIndex? (cfg.qkT bz bx by_) ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) = some [i.val, j.val] :=
        pointIndex?_dense2D (.fragment c) "qkT" 0 cfg.blockM cfg.blockN i.val j.val .fp32 i.isLt j.isLt
      rw [hpi]; dsimp only
      rw [hqkT_5 i j]
      unfold bwdPVal probabilityMasked bwdVisible
      by_cases hle : by_.val * cfg.blockM + i.val ≤ kBlk.val * cfg.blockN + j.val
      · simp [hle]
      · simp [hle]
    · simp only [hc, Bool.false_eq_true, ↓reduceIte, pure, Option.some.injEq] at h6
      rw [← h6, hqkT_5 i j]
      simp [bwdPVal, probabilityMasked, bwdVisible, hc]
  -- Value of do in σ7, σ8, σ10
  have hdo_7 : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
      σ7.cell ((cfg.doShared bz bx by_).addrAt [j.val, d.val]) =
        floatCell .fp16 (some (dO (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := by
    intro j d
    have hrd := copy_read_store_idx ag (sf := .fp16) (df := .fp16) rfl rfl rfl h7
      (idx := [j.val, d.val])
      (by simp [BwdConfig.qGlobalTile, dense2D, Expr.Region.extents, Expr.inBounds, j.isLt, d.isLt])
      (by simp [BwdConfig.doShared, dense2D, Expr.Region.extents, Expr.inBounds, j.isLt, d.isLt])
    have haddr : (cfg.qGlobalTile "dO" bz bx kBlk.val).addrAt [j.val, d.val] =
        global4DAddr cfg.H cfg.T cfg.D "dO" bz.val bx.val (kBlk.val * cfg.blockN + j.val) d.val := by
      simp only [BwdConfig.qGlobalTile, addrAt_dense2D, global4DAddr]; congr 1; ring
    have hcell : σ6.cell ((cfg.qGlobalTile "dO" bz bx kBlk.val).addrAt [j.val, d.val]) =
        floatCell .fp16 (some (dO (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := by
      rw [(hGlob _ rfl).2.2.2.2.2.1, haddr]
      exact hDOIn bz bx ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ d
    rw [hrd, hcell, readFloat_floatCell]; rfl
  have hdo_8 : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
      σ8.cell ((cfg.doShared bz bx by_).addrAt [j.val, d.val]) =
        floatCell .fp16 (some (dO (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := fun j d =>
    ((clearContract_sound _ _).frame h8 (dense2D_not_mem_of_ne (Or.inl (by simp [BwdConfig.doShared, dense2D, Expr.Region.addrAt])))).trans (hdo_7 j d)
  have hdo_10 : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
      σ10.cell ((cfg.doShared bz bx by_).addrAt [j.val, d.val]) =
        floatCell .fp16 (some (dO (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := fun j d =>
    (copy_frame_not_mem .triv _ h10 (dense2D_not_mem_of_ne (Or.inl (by simp [BwdConfig.doShared, dense2D, Expr.Region.addrAt])))).trans
      ((gemm_frame_not_mem _ _ h9 (dense2D_not_mem_of_ne (Or.inl (by simp [BwdConfig.doShared, dense2D, Expr.Region.addrAt])))).trans (hdo_8 j d))
  -- Value of dsT in σ9 and σ12: dP(V, dO, qIdx, keyIdx)
  have hdsT_9 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      σ9.cell ((cfg.dsT bz bx by_).addrAt [i.val, j.val]) =
        floatCell .fp32 (some (dP (sliceBH v bz bx) (sliceBH dO bz bx)
          ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩)) := by
    intro i j
    have hdims : gemmDims? (cfg.vShared bz bx by_) (cfg.doShared bz bx by_) (cfg.dsT bz bx by_)
        false true = some (cfg.blockM, cfg.blockN, cfg.D) := by
      simp [gemmDims?, BwdConfig.vShared, BwdConfig.doShared, BwdConfig.dsT, dense2D, Expr.Region.extents]
    have hrd := gemmContract_read h9 hdims i.isLt j.isLt
    have hcl := clearContract_read ag h8 (p := (cfg.dsT bz bx by_).addrAt [i.val, j.val])
      (mem_cells_dense2D (.fragment c) "dsT" 0 cfg.blockM cfg.blockN i.val j.val .fp32 i.isLt j.isLt)
    have hzero : realValue (σ8.cell ((cfg.dsT bz bx by_).addrAt [i.val, j.val])) = some 0 := by
      rw [hcl]; rfl
    have hdot := gemmDot_eq_some_sum (cfg.vShared bz bx by_) (cfg.doShared bz bx by_) false true cfg.D i.val j.val σ8
      (fun d => if hd : d < cfg.D then v (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, ⟨d, hd⟩, ⟨⟩) else 0)
      (fun d => if hd : d < cfg.D then dO (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, ⟨d, hd⟩, ⟨⟩) else 0)
      (fun d hd => by
        simp only [gemmA, Bool.false_eq_true, ↓reduceIte, dif_pos hd]
        rw [(hVS_all i ⟨d, hd⟩).1, hVS i ⟨d, hd⟩, realValue_floatCell])
      (fun d hd => by
        simp only [gemmB, ↓reduceIte, dif_pos hd]
        rw [hdo_8 j ⟨d, hd⟩, realValue_floatCell])
    rw [hrd, hzero, hdot]
    simp only [Bool.false_eq_true, ↓reduceIte, Fin.is_lt, ↓reduceDIte]
    show accumCell .fp32 (some (0 + _)) = floatCell .fp32 (some _)
    simp only [accumCell, floatCell, zero_add, dP, sliceBH]
    congr 2; apply Finset.sum_congr rfl; intro d _; ring
  -- qkT preserved σ6 → σ9 → σ12
  have hqkT_9 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      σ9.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) =
        σ6.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) := by
    intro i j
    let p := (cfg.qkT bz bx by_).addrAt [i.val, j.val]
    have f7 : σ7.cell p = σ6.cell p := copy_frame_not_mem .triv _ h7 (dense2D_not_mem_of_ne (Or.inl (by simp [p, BwdConfig.qkT, dense2D, Expr.Region.addrAt])))
    have f8 : σ8.cell p = σ7.cell p := (clearContract_sound _ _).frame h8 (dense2D_not_mem_of_ne (Or.inr (by simp [p, BwdConfig.qkT, dense2D, Expr.Region.addrAt])))
    have f9 : σ9.cell p = σ8.cell p := gemm_frame_not_mem _ _ h9 (dense2D_not_mem_of_ne (Or.inr (by simp [p, BwdConfig.qkT, dense2D, Expr.Region.addrAt])))
    exact f9.trans (f8.trans f7)
  -- Value of qkT_cast in σ10
  have hqkTCast_10 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      σ10.cell ((cfg.qkTCast bz bx by_).addrAt [i.val, j.val]) =
        floatCell .fp16 (some (bwdPVal isCausal q k lseNat bz bx
          ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩)) := by
    intro i j
    have hrd := copy_read_cast_idx ag (sf := .fp32) (df := .fp16) rfl rfl
      (by simp [BwdConfig.qkT, BwdConfig.qkTCast, dense2D]) rfl h10
      (idx := [i.val, j.val])
      (by simp [BwdConfig.qkT, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, j.isLt])
      (by simp [BwdConfig.qkTCast, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, j.isLt])
    rw [hrd, hqkT_9 i j, hqkT_6 i j, readFloat_floatCell]; rfl
  -- dv unchanged from σ to σ10
  have hdv_10 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ10.cell ((cfg.dvFrag bz bx by_).addrAt [i.val, d.val]) = floatCell .fp32 (some (dvPrev i d)) := by
    intro i d
    let p := (cfg.dvFrag bz bx by_).addrAt [i.val, d.val]
    have hsp : p.space = .fragment c := rfl
    have hrg : p.region = ⟨"dv"⟩ := rfl
    have f1 : σ1.cell p = σ.cell p := copy_frame_not_mem .triv _ h1 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f2 : σ2.cell p = σ1.cell p := (clearContract_sound _ _).frame h2 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f3 : σ3.cell p = σ2.cell p := gemm_frame_not_mem _ _ h3 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f4 : σ4.cell p = σ3.cell p := copy_frame_not_mem .triv _ h4 (dense1D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f5 : σ5.cell p = σ4.cell p := write_frame_not_mem (by unfold bwdExp2Contract at h5; exact h5) (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f6 : σ6.cell p = σ5.cell p := hFr6 p (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f7 : σ7.cell p = σ6.cell p := copy_frame_not_mem .triv _ h7 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f8 : σ8.cell p = σ7.cell p := (clearContract_sound _ _).frame h8 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f9 : σ9.cell p = σ8.cell p := gemm_frame_not_mem _ _ h9 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f10 : σ10.cell p = σ9.cell p := copy_frame_not_mem .triv _ h10 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    exact (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1))))))))).trans (hDV i d)
  -- Value of dv in σ11 and σ17
  have hdv_11 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ11.cell ((cfg.dvFrag bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp32 (some (dvPrev i d + Finset.univ.sum fun j : Fin cfg.blockN =>
          bwdPVal isCausal q k lseNat bz bx ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩
            ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ *
          dO (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := by
    intro i d
    have hdims : gemmDims? (cfg.qkTCast bz bx by_) (cfg.doShared bz bx by_) (cfg.dvFrag bz bx by_)
        false false = some (cfg.blockM, cfg.D, cfg.blockN) := by
      simp [gemmDims?, BwdConfig.qkTCast, BwdConfig.doShared, BwdConfig.dvFrag, dense2D, Expr.Region.extents]
    have hrd := gemmContract_read h11 hdims i.isLt d.isLt
    have hdot := gemmDot_eq_some_sum (cfg.qkTCast bz bx by_) (cfg.doShared bz bx by_) false false cfg.blockN i.val d.val σ10
      (fun j => if hj : j < cfg.blockN then
        bwdPVal isCausal q k lseNat bz bx ⟨kBlk.val * cfg.blockN + j, hQLt ⟨j, hj⟩⟩
          ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ else 0)
      (fun j => if hj : j < cfg.blockN then
        dO (bz, bx, ⟨kBlk.val * cfg.blockN + j, hQLt ⟨j, hj⟩⟩, d, ⟨⟩) else 0)
      (fun j hj => by
        simp only [gemmA, Bool.false_eq_true, ↓reduceIte, dif_pos hj]
        rw [hqkTCast_10 i ⟨j, hj⟩, realValue_floatCell])
      (fun j hj => by
        simp only [gemmB, Bool.false_eq_true, ↓reduceIte, dif_pos hj]
        rw [hdo_10 ⟨j, hj⟩ d, realValue_floatCell])
    rw [hrd, hdv_10 i d, realValue_floatCell, hdot]
    simp only [Bool.false_eq_true, ↓reduceIte, Fin.is_lt, ↓reduceDIte]
    rfl
  have hdv_17 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ17.cell ((cfg.dvFrag bz bx by_).addrAt [i.val, d.val]) =
        σ11.cell ((cfg.dvFrag bz bx by_).addrAt [i.val, d.val]) := by
    intro i d
    let p := (cfg.dvFrag bz bx by_).addrAt [i.val, d.val]
    have hsp : p.space = .fragment c := rfl
    have hrg : p.region = ⟨"dv"⟩ := rfl
    have f12 : σ12.cell p = σ11.cell p := copy_frame_not_mem .triv _ h12 (dense1D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f13 : σ13.cell p = σ12.cell p := write_frame_not_mem (by unfold bwdDsTCastContract at h13; exact h13) (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f14 : σ14.cell p = σ13.cell p := gemm_frame_not_mem _ _ h14 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f15 : σ15.cell p = σ14.cell p := copy_frame_not_mem .triv _ h15 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f16 : σ16.cell p = σ15.cell p := (clearContract_sound _ _).frame h16 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f17 : σ17.cell p = σ16.cell p := gemm_frame_not_mem _ _ h17 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    exact f17.trans (f16.trans (f15.trans (f14.trans (f13.trans f12))))
  -- Value of delta in σ12
  have hdel_12 : ∀ (j : Fin cfg.blockN),
      σ12.cell ((cfg.deltaShared bz bx by_).addrAt [j.val]) =
        floatCell .fp32 (some (deltaFn (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, ⟨⟩))) := by
    intro j
    have hrd := copy_read_store_idx ag (sf := .fp32) (df := .fp32) rfl rfl rfl h12
      (idx := [j.val])
      (by simp [BwdConfig.vecGlobalTile, dense1D, Expr.Region.extents, Expr.inBounds, j.isLt])
      (by simp [BwdConfig.deltaShared, dense1D, Expr.Region.extents, Expr.inBounds, j.isLt])
    have haddr : (cfg.vecGlobalTile "Delta" bz bx kBlk.val).addrAt [j.val] =
        global3DAddr cfg.H cfg.T "Delta" bz.val bx.val (kBlk.val * cfg.blockN + j.val) := by
      simp only [BwdConfig.vecGlobalTile, addrAt_dense1D, global3DAddr]; congr 1; omega
    have hcell : σ11.cell ((cfg.vecGlobalTile "Delta" bz bx kBlk.val).addrAt [j.val]) =
        floatCell .fp32 (some (deltaFn (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, ⟨⟩))) := by
      rw [(hGlob _ rfl).2.2.2.2.2.2.2.2.2.2.1, haddr]
      exact hDelIn bz bx ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩
    rw [hrd, hcell, readFloat_floatCell]; rfl
  -- Value of dsT_cast in σ13 and σ14
  have hdsTCast_13 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      σ13.cell ((cfg.dsTCast bz bx by_).addrAt [i.val, j.val]) =
        floatCell .fp16 (some (bwdDSVal isCausal q k v dO lseNat deltaFn bz bx
          ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ *
          defaultScale cfg.D)) := by
    intro i j
    obtain ⟨_, h13eq⟩ := writeContract_run (by unfold bwdDsTCastContract at h13; exact h13)
    have hmem : (cfg.dsTCast bz bx by_).addrAt [i.val, j.val] ∈ (cfg.dsTCast bz bx by_).cells :=
      mem_cells_dense2D (.fragment c) "dsT_cast" 0 cfg.blockM cfg.blockN i.val j.val .fp16 i.isLt j.isLt
    rw [h13eq, overlay_cell_of_mem σ12 _ hmem]
    have hpi : pointIndex? (cfg.dsTCast bz bx by_) ((cfg.dsTCast bz bx by_).addrAt [i.val, j.val]) = some [i.val, j.val] :=
      pointIndex?_dense2D (.fragment c) "dsT_cast" 0 cfg.blockM cfg.blockN i.val j.val .fp16 i.isLt j.isLt
    have hqk12 : σ12.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) =
        σ6.cell ((cfg.qkT bz bx by_).addrAt [i.val, j.val]) := by
      let p := (cfg.qkT bz bx by_).addrAt [i.val, j.val]
      have f10 : σ10.cell p = σ9.cell p := copy_frame_not_mem .triv _ h10 (dense2D_not_mem_of_ne (Or.inr (by simp [p, BwdConfig.qkT, dense2D, Expr.Region.addrAt])))
      have f11 : σ11.cell p = σ10.cell p := gemm_frame_not_mem _ _ h11 (dense2D_not_mem_of_ne (Or.inr (by simp [p, BwdConfig.qkT, dense2D, Expr.Region.addrAt])))
      have f12 : σ12.cell p = σ11.cell p := copy_frame_not_mem .triv _ h12 (dense1D_not_mem_of_ne (Or.inl (by simp [p, BwdConfig.qkT, dense2D, Expr.Region.addrAt])))
      exact f12.trans (f11.trans (f10.trans (hqkT_9 i j)))
    have hds12 : σ12.cell ((cfg.dsT bz bx by_).addrAt [i.val, j.val]) =
        σ9.cell ((cfg.dsT bz bx by_).addrAt [i.val, j.val]) := by
      let p := (cfg.dsT bz bx by_).addrAt [i.val, j.val]
      have f10 : σ10.cell p = σ9.cell p := copy_frame_not_mem .triv _ h10 (dense2D_not_mem_of_ne (Or.inr (by simp [p, BwdConfig.dsT, dense2D, Expr.Region.addrAt])))
      have f11 : σ11.cell p = σ10.cell p := gemm_frame_not_mem _ _ h11 (dense2D_not_mem_of_ne (Or.inr (by simp [p, BwdConfig.dsT, dense2D, Expr.Region.addrAt])))
      have f12 : σ12.cell p = σ11.cell p := copy_frame_not_mem .triv _ h12 (dense1D_not_mem_of_ne (Or.inl (by simp [p, BwdConfig.dsT, dense2D, Expr.Region.addrAt])))
      exact f12.trans (f11.trans f10)
    rw [hpi]; dsimp only
    rw [hqk12, hqkT_6 i j, hds12, hdsT_9 i j, hdel_12 j,
      readFloat_floatCell, readFloat_floatCell, readFloat_floatCell]
    rfl
  -- dk unchanged σ → σ13
  have hdk_13 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ13.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) = floatCell .fp32 (some (dkPrev i d)) := by
    intro i d
    let p := (cfg.dkFrag bz bx by_).addrAt [i.val, d.val]
    have hsp : p.space = .fragment c := rfl
    have hrg : p.region = ⟨"dk"⟩ := rfl
    have f1 : σ1.cell p = σ.cell p := copy_frame_not_mem .triv _ h1 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f2 : σ2.cell p = σ1.cell p := (clearContract_sound _ _).frame h2 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f3 : σ3.cell p = σ2.cell p := gemm_frame_not_mem _ _ h3 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f4 : σ4.cell p = σ3.cell p := copy_frame_not_mem .triv _ h4 (dense1D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f5 : σ5.cell p = σ4.cell p := write_frame_not_mem (by unfold bwdExp2Contract at h5; exact h5) (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f6 : σ6.cell p = σ5.cell p := hFr6 p (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f7 : σ7.cell p = σ6.cell p := copy_frame_not_mem .triv _ h7 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f8 : σ8.cell p = σ7.cell p := (clearContract_sound _ _).frame h8 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f9 : σ9.cell p = σ8.cell p := gemm_frame_not_mem _ _ h9 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f10 : σ10.cell p = σ9.cell p := copy_frame_not_mem .triv _ h10 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f11 : σ11.cell p = σ10.cell p := gemm_frame_not_mem _ _ h11 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f12 : σ12.cell p = σ11.cell p := copy_frame_not_mem .triv _ h12 (dense1D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f13 : σ13.cell p = σ12.cell p := write_frame_not_mem (by unfold bwdDsTCastContract at h13; exact h13) (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    exact (f13.trans (f12.trans (f11.trans (f10.trans (f9.trans (f8.trans (f7.trans (f6.trans (f5.trans (f4.trans (f3.trans (f2.trans f1)))))))))))).trans (hDK i d)
  -- Value of dk in σ14 and σ17
  have hdk_14 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ14.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp32 (some (dkPrev i d + Finset.univ.sum fun j : Fin cfg.blockN =>
          (bwdDSVal isCausal q k v dO lseNat deltaFn bz bx ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩
            ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ * defaultScale cfg.D) *
          q (bz, bx, ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩, d, ⟨⟩))) := by
    intro i d
    have hdims : gemmDims? (cfg.dsTCast bz bx by_) (cfg.qShared bz bx by_) (cfg.dkFrag bz bx by_)
        false false = some (cfg.blockM, cfg.D, cfg.blockN) := by
      simp [gemmDims?, BwdConfig.dsTCast, BwdConfig.qShared, BwdConfig.dkFrag, dense2D, Expr.Region.extents]
    have hrd := gemmContract_read h14 hdims i.isLt d.isLt
    have hdot := gemmDot_eq_some_sum (cfg.dsTCast bz bx by_) (cfg.qShared bz bx by_) false false cfg.blockN i.val d.val σ13
      (fun j => if hj : j < cfg.blockN then
        bwdDSVal isCausal q k v dO lseNat deltaFn bz bx ⟨kBlk.val * cfg.blockN + j, hQLt ⟨j, hj⟩⟩
          ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ * defaultScale cfg.D else 0)
      (fun j => if hj : j < cfg.blockN then
        q (bz, bx, ⟨kBlk.val * cfg.blockN + j, hQLt ⟨j, hj⟩⟩, d, ⟨⟩) else 0)
      (fun j hj => by
        simp only [gemmA, Bool.false_eq_true, ↓reduceIte, dif_pos hj]
        rw [hdsTCast_13 i ⟨j, hj⟩, realValue_floatCell])
      (fun j hj => by
        simp only [gemmB, Bool.false_eq_true, ↓reduceIte, dif_pos hj]
        rw [hq_13 ⟨j, hj⟩ d, realValue_floatCell])
    rw [hrd, hdk_13 i d, realValue_floatCell, hdot]
    simp only [Bool.false_eq_true, ↓reduceIte, Fin.is_lt, ↓reduceDIte]
    rfl
  have hdk_17 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ17.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) =
        σ14.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) := by
    intro i d
    let p := (cfg.dkFrag bz bx by_).addrAt [i.val, d.val]
    have hsp : p.space = .fragment c := rfl
    have hrg : p.region = ⟨"dk"⟩ := rfl
    have f15 : σ15.cell p = σ14.cell p := copy_frame_not_mem .triv _ h15 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f16 : σ16.cell p = σ15.cell p := (clearContract_sound _ _).frame h16 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    have f17 : σ17.cell p = σ16.cell p := gemm_frame_not_mem _ _ h17 (dense2D_not_mem_of_ne (Or.inr (by rw [hrg]; decide)))
    exact f17.trans (f16.trans f15)
  -- Value of dsT_shared in σ15 and σ16
  have hdsTS_16 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      σ16.cell ((cfg.dsTShared bz bx by_).addrAt [i.val, j.val]) =
        floatCell .fp16 (some (bwdDSVal isCausal q k v dO lseNat deltaFn bz bx
          ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ *
          defaultScale cfg.D)) := by
    intro i j
    have hrd := copy_read_store_idx ag (sf := .fp16) (df := .fp16) rfl rfl rfl h15
      (idx := [i.val, j.val])
      (by simp [BwdConfig.dsTCast, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, j.isLt])
      (by simp [BwdConfig.dsTShared, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, j.isLt])
    have h14c : σ14.cell ((cfg.dsTCast bz bx by_).addrAt [i.val, j.val]) =
        σ13.cell ((cfg.dsTCast bz bx by_).addrAt [i.val, j.val]) :=
      gemm_frame_not_mem _ _ h14 (dense2D_not_mem_of_ne (Or.inr (by simp [BwdConfig.dsTCast, dense2D, Expr.Region.addrAt])))
    have h16f : σ16.cell ((cfg.dsTShared bz bx by_).addrAt [i.val, j.val]) =
        σ15.cell ((cfg.dsTShared bz bx by_).addrAt [i.val, j.val]) :=
      (clearContract_sound _ _).frame h16 (dense2D_not_mem_of_ne (Or.inl (by simp [BwdConfig.dsTShared, dense2D, Expr.Region.addrAt])))
    rw [h16f, hrd, h14c, hdsTCast_13 i j, readFloat_floatCell]; rfl
  -- Value of dq in σ17: dsT_sharedᵀ @ K_shared
  have hdq_17 : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
      σ17.cell ((cfg.dqFrag bz bx by_).addrAt [j.val, d.val]) =
        floatCell .fp32 (some (defaultScale cfg.D * Finset.univ.sum fun i : Fin cfg.blockM =>
          bwdDSVal isCausal q k v dO lseNat deltaFn bz bx
            ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ *
          k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩))) := by
    intro j d
    have hdims : gemmDims? (cfg.dsTShared bz bx by_) (cfg.kShared bz bx by_) (cfg.dqFrag bz bx by_)
        true false = some (cfg.blockN, cfg.D, cfg.blockM) := by
      simp [gemmDims?, BwdConfig.dsTShared, BwdConfig.kShared, BwdConfig.dqFrag, dense2D, Expr.Region.extents]
    have hrd := gemmContract_read h17 hdims j.isLt d.isLt
    have hcl := clearContract_read ag h16 (p := (cfg.dqFrag bz bx by_).addrAt [j.val, d.val])
      (mem_cells_dense2D (.fragment c) "dq" 0 cfg.blockN cfg.D j.val d.val .fp32 j.isLt d.isLt)
    have hzero : realValue (σ16.cell ((cfg.dqFrag bz bx by_).addrAt [j.val, d.val])) = some 0 := by
      rw [hcl]; rfl
    have hdot := gemmDot_eq_some_sum (cfg.dsTShared bz bx by_) (cfg.kShared bz bx by_) true false cfg.blockM j.val d.val σ16
      (fun i => if hi : i < cfg.blockM then
        bwdDSVal isCausal q k v dO lseNat deltaFn bz bx
          ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ ⟨by_.val * cfg.blockM + i, hKeyLt ⟨i, hi⟩⟩ *
        defaultScale cfg.D else 0)
      (fun i => if hi : i < cfg.blockM then
        k (bz, bx, ⟨by_.val * cfg.blockM + i, hKeyLt ⟨i, hi⟩⟩, d, ⟨⟩) else 0)
      (fun i hi => by
        simp only [gemmA, ↓reduceIte, dif_pos hi]
        rw [hdsTS_16 ⟨i, hi⟩ j, realValue_floatCell])
      (fun i hi => by
        simp only [gemmB, Bool.false_eq_true, ↓reduceIte, dif_pos hi]
        rw [(hKS_all ⟨i, hi⟩ d).2.1, hKS ⟨i, hi⟩ d, realValue_floatCell])
    rw [hrd, hzero, hdot]
    simp only [Bool.false_eq_true, ↓reduceIte, Fin.is_lt, ↓reduceDIte]
    show accumCell .fp32 (some (0 + _)) = floatCell .fp32 (some _)
    simp only [accumCell, floatCell, zero_add]
    congr 2
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro i _; ring
  -- Step 18: emit signed A5.6 atomicRMW .add events for dQ
  let dqVal : Fin cfg.blockN → Fin cfg.D → ℝ := fun j d =>
    defaultScale cfg.D * Finset.univ.sum fun i : Fin cfg.blockM =>
      bwdDSVal isCausal q k v dO lseNat deltaFn bz bx
        ⟨kBlk.val * cfg.blockN + j.val, hQLt j⟩ ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ *
      k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩)
  let mkEm : List Nat → Emission := fun idx =>
    let j := idx.headD 0
    let d := (idx.drop 1).headD 0
    let v := if hj : j < cfg.blockN then if hd : d < cfg.D then dqVal ⟨j, hj⟩ ⟨d, hd⟩ else 0 else 0
    ⟨ag, .access .update (global4DAddr cfg.H cfg.T cfg.D "dQ" bz.val bx.val (kBlk.val * cfg.blockN + j) d)
      (.atomic .gpu .relaxed), .update (AtomicKind.add.apply (floatCell .fp32 (some v)))⟩
  have hemit : emitBwdAtomicAddDQ cfg bz bx by_ kBlk.val σ17 =
      some ((Expr.indices [cfg.blockN, cfg.D]).map mkEm) := by
    unfold emitBwdAtomicAddDQ
    have hmapM : ∀ (xs : List (List Nat)), (∀ idx ∈ xs, idx ∈ Expr.indices [cfg.blockN, cfg.D]) →
        xs.mapM (fun idx =>
          let i := idx.headD 0
          let j := (idx.drop 1).headD 0
          let val := σ17.cell ((cfg.dqFrag bz bx by_).addrAt [i, j])
          atomicRMW .add ag (global4DAddr cfg.H cfg.T cfg.D "dQ" bz.val bx.val (kBlk.val * cfg.blockN + i) j)
            val none) = some (xs.map mkEm) := by
      intro xs hxs
      induction xs with
      | nil => rfl
      | cons idx rest ih =>
        have hmem := hxs idx (by simp)
        have hib := Expr.mem_indices.1 hmem
        rcases idx with _ | ⟨j, _ | ⟨d, _ | _⟩⟩ <;> simp [Expr.inBounds] at hib
        obtain ⟨hj, hd⟩ := hib
        have hv : σ17.cell ((cfg.dqFrag bz bx by_).addrAt [j, d]) =
            floatCell .fp32 (some (dqVal ⟨j, hj⟩ ⟨d, hd⟩)) := hdq_17 ⟨j, hj⟩ ⟨d, hd⟩
        have hat : atomicRMW .add ag
            (global4DAddr cfg.H cfg.T cfg.D "dQ" bz.val bx.val (kBlk.val * cfg.blockN + j) d)
            (σ17.cell ((cfg.dqFrag bz bx by_).addrAt [j, d])) none = some (mkEm [j, d]) := by
          rw [hv]
          have heq := atomicRMW_eq .add ag
            (global4DAddr cfg.H cfg.T cfg.D "dQ" bz.val bx.val (kBlk.val * cfg.blockN + j) d)
            (value := floatCell .fp32 (some (dqVal ⟨j, hj⟩ ⟨d, hd⟩))) (order := none)
            (by simp [atomicDType, floatCell, MemCell.of, floatDType?])
          simpa [mkEm, hj, hd] using heq
        simp only [List.mapM_cons, List.headD_cons, List.drop_succ_cons, List.drop_zero, hat,
          Option.bind_eq_bind, Option.bind_some,
          ih (fun x hx => hxs x (List.mem_cons_of_mem _ hx)), List.map_cons]
        rfl
    exact hmapM _ (fun _ h => h)
  have hrun : runBwdLoopStep cfg isCausal bz bx by_ kBlk.val σ =
      some (σ17, (Expr.indices [cfg.blockN, cfg.D]).map mkEm) := by
    unfold runBwdLoopStep
    dsimp only
    rw [show cfg.agent bz bx by_ = ag from rfl]
    cases hc : isCausal
    · simp only [hc, Bool.false_eq_true, ↓reduceIte, pure, Option.some.injEq] at h6
      subst h6
      simp only [Option.bind_eq_bind, h1, h2, h3, h4, h5, h7, h8, h9, h10, h11, h12, h13, h14,
        h15, h16, h17, hemit, Option.bind_some, Bool.false_eq_true, ↓reduceIte, pure]
    · simp only [hc, ↓reduceIte] at h6
      simp only [Option.bind_eq_bind, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14,
        h15, h16, h17, hemit, Option.bind_some, ↓reduceIte, pure]
  refine ⟨σ17, (Expr.indices [cfg.blockN, cfg.D]).map mkEm, hrun,
    fun p hp => (hGlob p hp).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2,
    fun i d => (hKS_all i d).2.2,
    fun i d => (hVS_all i d).2,
    fun i d => (hdv_17 i d).trans (hdv_11 i d),
    fun i d => (hdk_17 i d).trans (hdk_14 i d),
    ?_, ?_, ?_⟩
  · intro e he
    rcases List.mem_map.1 he with ⟨idx, _, rfl⟩
    exact ⟨ag, _, _, rfl⟩
  · intro e he
    rcases List.mem_map.1 he with ⟨idx, _, rfl⟩
    exact ⟨rfl, rfl⟩
  · -- Compute sum of atomicAddPayloadAt over the emitted tile
    intro b' h' s' d'
    rw [List.map_map]
    -- Convert Expr.indices [blockN, D] sum to Fin blockN × Fin D sum
    have hidx_sum : ∀ (f : Nat → Nat → ℝ),
        ((Expr.indices [cfg.blockN, cfg.D]).map fun idx => f (idx.headD 0) ((idx.drop 1).headD 0)).sum =
        Finset.univ.sum fun j : Fin cfg.blockN => Finset.univ.sum fun d : Fin cfg.D => f j.val d.val := by
      intro f
      have hrange_sum : ∀ (N : Nat) (g : Nat → ℝ),
          ((List.range N).map g).sum = Finset.univ.sum fun x : Fin N => g x.val := by
        intro N g
        induction N with
        | zero => simp
        | succ N ih =>
          rw [List.range_succ, List.map_append, List.sum_append, ih, List.map_singleton,
            List.sum_singleton, Fin.sum_univ_castSucc]
          rfl
      have hflat : ∀ (xs : List Nat) (g : Nat → List ℝ),
          (xs.flatMap g).sum = (xs.map fun x => (g x).sum).sum := by
        intro xs g
        induction xs with
        | nil => rfl
        | cons x xs ih => simp [List.flatMap_cons, List.sum_append, ih]
      have hidx_list : Expr.indices [cfg.blockN, cfg.D] =
          (List.range cfg.blockN).flatMap (fun j => (List.range cfg.D).map (fun d => [j, d])) := by
        simp only [Expr.indices, List.map_cons, List.map_nil]
        congr 1; funext j
        have h1 : ∀ xs : List Nat, (xs.flatMap fun d => [[d]]).map (j :: ·) = xs.map fun d => [j, d] := by
          intro xs; induction xs with
          | nil => rfl
          | cons d ds ih => simp [List.flatMap_cons, ih]
        exact h1 (List.range cfg.D)
      rw [hidx_list, List.map_flatMap, hflat]
      have hinner : (List.range cfg.blockN).map (fun x =>
          (((List.range cfg.D).map fun d => [x, d]).map fun idx => f (idx.headD 0) ((idx.drop 1).headD 0)).sum) =
          (List.range cfg.blockN).map (fun j => ((List.range cfg.D).map fun d => f j d).sum) := by
        apply List.map_congr_left
        intro j _
        rw [List.map_map]
        rfl
      rw [hinner, hrange_sum cfg.blockN (fun j => ((List.range cfg.D).map (fun d => f j d)).sum)]
      apply Finset.sum_congr rfl; intro j _
      exact hrange_sum cfg.D (fun d => f j.val d)
    have hcomp : ((Expr.indices [cfg.blockN, cfg.D]).map
        (atomicAddPayloadAt (global4DAddr cfg.H cfg.T cfg.D "dQ" b'.val h'.val s'.val d'.val) ∘ mkEm)).sum =
        Finset.univ.sum fun j : Fin cfg.blockN => Finset.univ.sum fun d : Fin cfg.D =>
          if global4DAddr cfg.H cfg.T cfg.D "dQ" bz.val bx.val (kBlk.val * cfg.blockN + j.val) d.val =
             global4DAddr cfg.H cfg.T cfg.D "dQ" b'.val h'.val s'.val d'.val
          then dqVal j d else 0 := by
      have hfn : (atomicAddPayloadAt (global4DAddr cfg.H cfg.T cfg.D "dQ" b'.val h'.val s'.val d'.val) ∘ mkEm) =
          (fun idx =>
            if global4DAddr cfg.H cfg.T cfg.D "dQ" bz.val bx.val (kBlk.val * cfg.blockN + idx.headD 0) ((idx.drop 1).headD 0) =
               global4DAddr cfg.H cfg.T cfg.D "dQ" b'.val h'.val s'.val d'.val
            then (if hj : idx.headD 0 < cfg.blockN then if hd : (idx.drop 1).headD 0 < cfg.D then dqVal ⟨idx.headD 0, hj⟩ ⟨(idx.drop 1).headD 0, hd⟩ else 0 else 0)
            else 0) := by
        funext idx
        simp only [Function.comp_apply, mkEm]
        exact atomicAddPayloadAt_eq ag _ _ _
      rw [hfn, hidx_sum (fun j d =>
        if global4DAddr cfg.H cfg.T cfg.D "dQ" bz.val bx.val (kBlk.val * cfg.blockN + j) d =
           global4DAddr cfg.H cfg.T cfg.D "dQ" b'.val h'.val s'.val d'.val
        then (if hj : j < cfg.blockN then if hd : d < cfg.D then dqVal ⟨j, hj⟩ ⟨d, hd⟩ else 0 else 0)
        else 0)]
      simp only [Fin.is_lt, ↓reduceDIte]
    rw [hcomp]
    -- Injectivity of global4DAddr on valid Fin coordinates
    have hinj : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
        global4DAddr cfg.H cfg.T cfg.D "dQ" bz.val bx.val (kBlk.val * cfg.blockN + j.val) d.val =
        global4DAddr cfg.H cfg.T cfg.D "dQ" b'.val h'.val s'.val d'.val ↔
        (b' = bz ∧ h' = bx ∧ kBlk.val * cfg.blockN + j.val = s'.val ∧ d = d') := by
      intro j d
      constructor
      · intro heq
        have hoff : ((bz.val * cfg.H + bx.val) * cfg.T + (kBlk.val * cfg.blockN + j.val)) * cfg.D + d.val =
            ((b'.val * cfg.H + h'.val) * cfg.T + s'.val) * cfg.D + d'.val := by
          simpa [global4DAddr] using congrArg Addr.offset heq
        have hq1 := hQLt j; have hs1 := s'.isLt
        obtain ⟨hbase, hdEq⟩ := nat_mul_add_inj d.isLt d'.isLt hoff
        obtain ⟨hbh, hsEq⟩ := nat_mul_add_inj hq1 hs1 hbase
        obtain ⟨hbzEq, hbxEq⟩ := nat_mul_add_inj bx.isLt h'.isLt hbh
        exact ⟨Fin.ext hbzEq.symm, Fin.ext hbxEq.symm, hsEq, Fin.ext hdEq⟩
      · rintro ⟨rfl, rfl, hsEq, rfl⟩
        simp [global4DAddr, hsEq]
    by_cases hcond : b' = bz ∧ h' = bx ∧ kBlk.val * cfg.blockN ≤ s'.val ∧ s'.val < (kBlk.val + 1) * cfg.blockN
    · obtain ⟨rfl, rfl, hlo, hhi⟩ := hcond
      simp only [true_and, hlo, hhi, ↓reduceIte]
      have hj0Lt : s'.val - kBlk.val * cfg.blockN < cfg.blockN := by
        rw [Nat.add_mul, Nat.one_mul] at hhi; omega
      let j0 : Fin cfg.blockN := ⟨s'.val - kBlk.val * cfg.blockN, hj0Lt⟩
      have hj0Eq : kBlk.val * cfg.blockN + j0.val = s'.val := by simp [j0]; omega
      rw [Finset.sum_eq_single j0]
      · rw [Finset.sum_eq_single d']
        · rw [if_pos ((hinj j0 d').2 ⟨rfl, rfl, hj0Eq, rfl⟩)]
          have hfin : (⟨kBlk.val * cfg.blockN + j0.val, hQLt j0⟩ : Fin cfg.T) = s' := Fin.ext hj0Eq
          simp only [dqVal, hfin]
        · intro d _ hdne
          rw [if_neg (fun h => hdne ((hinj j0 d).1 h).2.2.2)]
        · intro h; exact absurd (Finset.mem_univ _) h
      · intro j _ hjne
        apply Finset.sum_eq_zero; intro d _
        rw [if_neg (fun h => hjne (Fin.ext (by
          have hs := ((hinj j d).1 h).2.2.1; simp [j0]; omega)))]
      · intro h; exact absurd (Finset.mem_univ _) h
    · rw [if_neg hcond]
      apply Finset.sum_eq_zero; intro j _
      apply Finset.sum_eq_zero; intro d _
      rw [if_neg]
      intro h
      obtain ⟨rfl, rfl, hsEq, rfl⟩ := (hinj j d).1 h
      have hjLt := j.isLt
      have hhi : s'.val < (kBlk.val + 1) * cfg.blockN := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      exact hcond ⟨rfl, rfl, by omega, hhi⟩

/-- **Stage 2 Per-CTA Correctness (`flashattn_bwd`, general `isCausal`, `lseNat`, `deltaFn`):**
Every KV-block CTA `(bz, bx, by_)` completes through signed A5.2/A5.3/A5.5/A5.6 contracts:
- writes exact `.fp16` `dV` and `dK` on its owned `[by_*blockM .. (by_+1)*blockM)` slice,
- emits exact `.fp32` signed A5.6 `atomicRMW .add` events for `dQ`,
- preserves every global cell outside its own `dV` and `dK` slices (including all 6 inputs!). -/
theorem bwd_cta_correct_gen (cfg : BwdConfig) (isCausal : Bool)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseNat deltaFn : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ) (σ : DistState)
    (hIn : BwdInputsLoaded cfg σ q k v dO lseNat deltaFn) :
    ∃ σ' es, runBwdCTA cfg isCausal bz bx by_ σ = some (σ', es) ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
        let keyIdx : Fin cfg.T := ⟨by_.val * cfg.blockM + i.val, by
          have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
            Nat.mul_le_mul_right cfg.blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
        σ'.cell (global4DAddr cfg.H cfg.T cfg.D "dV" bz.val bx.val keyIdx.val d.val) =
          floatCell .fp16 (some (Finset.univ.sum fun qIdx : Fin cfg.T =>
            bwdPVal isCausal q k lseNat bz bx qIdx keyIdx * dO (bz, bx, qIdx, d, ⟨⟩))) ∧
        σ'.cell (global4DAddr cfg.H cfg.T cfg.D "dK" bz.val bx.val keyIdx.val d.val) =
          floatCell .fp16 (some (defaultScale cfg.D * Finset.univ.sum fun qIdx : Fin cfg.T =>
            bwdDSVal isCausal q k v dO lseNat deltaFn bz bx qIdx keyIdx *
              q (bz, bx, qIdx, d, ⟨⟩)))) ∧
      (∀ e ∈ es, IsFp32AtomicAdd e) ∧
      (∀ e ∈ es, match e.event with
        | .access .update p _ => p.space = .global 0 ∧ p.region = ⟨"dQ"⟩
        | _ => False) ∧
      (∀ (b' : Fin cfg.B) (h' : Fin cfg.H) (s' : Fin cfg.T) (d' : Fin cfg.D),
        (es.map (atomicAddPayloadAt (global4DAddr cfg.H cfg.T cfg.D "dQ" b'.val h'.val s'.val d'.val))).sum =
          if b' = bz ∧ h' = bx then
            defaultScale cfg.D * Finset.univ.sum fun i : Fin cfg.blockM =>
              let keyIdx : Fin cfg.T := ⟨by_.val * cfg.blockM + i.val, by
                have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
                  Nat.mul_le_mul_right cfg.blockM by_.isLt
                rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
              bwdDSVal isCausal q k v dO lseNat deltaFn bz bx s' keyIdx *
                k (bz, bx, keyIdx, d', ⟨⟩)
          else 0) ∧
      (∀ p : Addr, p.space = .global 0 →
        p ∉ (cfg.kvGlobalTile "dV" bz bx by_).cells →
        p ∉ (cfg.kvGlobalTile "dK" bz bx by_).cells →
        σ'.cell p = σ.cell p) := by
  let c := cfg.cta bz bx by_
  let ag := cfg.agent bz bx by_
  have hKeyLt : ∀ i : Fin cfg.blockM, by_.val * cfg.blockM + i.val < cfg.T := fun i => by
    have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
      Nat.mul_le_mul_right cfg.blockM by_.isLt
    rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega
  -- Prologue: copy K, copy V, clear dv, clear dk
  obtain ⟨σ1, h1⟩ : ∃ s, (copyContract .triv ag (cfg.kvGlobalTile "K" bz bx by_)
      (cfg.kShared bz bx by_)).run σ = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.global 0) (.shared c) (by simp [copySpace, c, BwdConfig.cta]) (by simp [copySpace]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, dense2D]) (Or.inl (by simp)))⟩
  obtain ⟨σ2, h2⟩ : ∃ s, (copyContract .triv ag (cfg.kvGlobalTile "V" bz bx by_)
      (cfg.vShared bz bx by_)).run σ1 = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.global 0) (.shared c) (by simp [copySpace, c, BwdConfig.cta]) (by simp [copySpace]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, dense2D]) (Or.inl (by simp)))⟩
  obtain ⟨σ3, h3⟩ : ∃ s, (clearContract ag (cfg.dvFrag bz bx by_)).run σ2 = some s :=
    ⟨_, (clearContract ag _).run_eq_some_of_pre ⟨rfl, rfl, by
      simp [ag, BwdConfig.agent, BwdConfig.dvFrag, dense2D, ViewName.visible_iff_accessible, Accessible, Agent.within, Agent.cta?]⟩⟩
  obtain ⟨σ4, h4⟩ : ∃ s, (clearContract ag (cfg.dkFrag bz bx by_)).run σ3 = some s :=
    ⟨_, (clearContract ag _).run_eq_some_of_pre ⟨rfl, rfl, by
      simp [ag, BwdConfig.agent, BwdConfig.dkFrag, dense2D, ViewName.visible_iff_accessible, Accessible, Agent.within, Agent.cta?]⟩⟩
  have hGlob4 : ∀ p : Addr, p.space = .global 0 → σ4.cell p = σ.cell p := by
    intro p hp
    have f1 : σ1.cell p = σ.cell p := copy_frame_not_mem .triv _ h1 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f2 : σ2.cell p = σ1.cell p := copy_frame_not_mem .triv _ h2 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f3 : σ3.cell p = σ2.cell p := (clearContract_sound _ _).frame h3 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    have f4 : σ4.cell p = σ3.cell p := (clearContract_sound _ _).frame h4 (dense2D_not_mem_of_ne (Or.inl (by simp [hp])))
    exact f4.trans (f3.trans (f2.trans f1))
  have hKS4 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ4.cell ((cfg.kShared bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp16 (some (k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩))) := by
    intro i d
    let p := (cfg.kShared bz bx by_).addrAt [i.val, d.val]
    have hrd := copy_read_store_idx ag (sf := .fp16) (df := .fp16) rfl rfl rfl h1
      (idx := [i.val, d.val])
      (by simp [BwdConfig.kvGlobalTile, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
      (by simp [BwdConfig.kShared, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
    have haddr : (cfg.kvGlobalTile "K" bz bx by_).addrAt [i.val, d.val] =
        global4DAddr cfg.H cfg.T cfg.D "K" bz.val bx.val (by_.val * cfg.blockM + i.val) d.val := by
      simp only [BwdConfig.kvGlobalTile, addrAt_dense2D, global4DAddr]; congr 1; ring
    have hcell : σ.cell ((cfg.kvGlobalTile "K" bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp16 (some (k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩))) := by
      rw [haddr]; exact hIn.2.1 bz bx ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ d
    have f2 : σ2.cell p = σ1.cell p := copy_frame_not_mem .triv _ h2 (dense2D_not_mem_of_ne (Or.inr (by simp [p, BwdConfig.kShared, dense2D, Expr.Region.addrAt])))
    have f3 : σ3.cell p = σ2.cell p := (clearContract_sound _ _).frame h3 (dense2D_not_mem_of_ne (Or.inl (by simp [p, BwdConfig.kShared, dense2D, Expr.Region.addrAt])))
    have f4 : σ4.cell p = σ3.cell p := (clearContract_sound _ _).frame h4 (dense2D_not_mem_of_ne (Or.inl (by simp [p, BwdConfig.kShared, dense2D, Expr.Region.addrAt])))
    exact (f4.trans (f3.trans f2)).trans (by rw [hrd, hcell, readFloat_floatCell]; rfl)
  have hVS4 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ4.cell ((cfg.vShared bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp16 (some (v (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩))) := by
    intro i d
    let p := (cfg.vShared bz bx by_).addrAt [i.val, d.val]
    have hrd := copy_read_store_idx ag (sf := .fp16) (df := .fp16) rfl rfl rfl h2
      (idx := [i.val, d.val])
      (by simp [BwdConfig.kvGlobalTile, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
      (by simp [BwdConfig.vShared, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
    have haddr : (cfg.kvGlobalTile "V" bz bx by_).addrAt [i.val, d.val] =
        global4DAddr cfg.H cfg.T cfg.D "V" bz.val bx.val (by_.val * cfg.blockM + i.val) d.val := by
      simp only [BwdConfig.kvGlobalTile, addrAt_dense2D, global4DAddr]; congr 1; ring
    have hcell : σ1.cell ((cfg.kvGlobalTile "V" bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp16 (some (v (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩))) := by
      have f1 : σ1.cell ((cfg.kvGlobalTile "V" bz bx by_).addrAt [i.val, d.val]) =
          σ.cell ((cfg.kvGlobalTile "V" bz bx by_).addrAt [i.val, d.val]) :=
        copy_frame_not_mem .triv _ h1 (dense2D_not_mem_of_ne (Or.inl (by simp [BwdConfig.kvGlobalTile, dense2D, Expr.Region.addrAt])))
      rw [f1, haddr]; exact hIn.2.2.1 bz bx ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ d
    have f3 : σ3.cell p = σ2.cell p := (clearContract_sound _ _).frame h3 (dense2D_not_mem_of_ne (Or.inl (by simp [p, BwdConfig.vShared, dense2D, Expr.Region.addrAt])))
    have f4 : σ4.cell p = σ3.cell p := (clearContract_sound _ _).frame h4 (dense2D_not_mem_of_ne (Or.inl (by simp [p, BwdConfig.vShared, dense2D, Expr.Region.addrAt])))
    exact (f4.trans f3).trans (by rw [hrd, hcell, readFloat_floatCell]; rfl)
  have hDV4 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ4.cell ((cfg.dvFrag bz bx by_).addrAt [i.val, d.val]) = floatCell .fp32 (some 0) := by
    intro i d
    let p := (cfg.dvFrag bz bx by_).addrAt [i.val, d.val]
    have f4 : σ4.cell p = σ3.cell p := (clearContract_sound _ _).frame h4 (dense2D_not_mem_of_ne (Or.inr (by simp [p, BwdConfig.dvFrag, dense2D, Expr.Region.addrAt])))
    have hcl := clearContract_read ag h3 (p := p) (mem_cells_dense2D (.fragment c) "dv" 0 cfg.blockM cfg.D i.val d.val .fp32 i.isLt d.isLt)
    exact f4.trans hcl
  have hDK4 : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
      σ4.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) = floatCell .fp32 (some 0) := by
    intro i d
    exact clearContract_read ag h4 (p := (cfg.dkFrag bz bx by_).addrAt [i.val, d.val])
      (mem_cells_dense2D (.fragment c) "dk" 0 cfg.blockM cfg.D i.val d.val .fp32 i.isLt d.isLt)
  -- Loop induction over m ≤ cfg.qBlocks - loopStart
  let st := cfg.loopStart isCausal by_
  have hst_le : st ≤ cfg.qBlocks := by
    unfold st BwdConfig.loopStart
    split_ifs
    · exact cfg.causalLoopStart_le_qBlocks by_
    · exact Nat.zero_le _
  have hloop : ∀ m (hm : m ≤ cfg.qBlocks - st), ∃ σm esm,
      ((List.range m).map (· + st)).foldlM
        (fun (acc : DistState × List Emission) k => do
          let (s', es') ← runBwdLoopStep cfg isCausal bz bx by_ k acc.1
          pure (s', acc.2 ++ es'))
        (σ4, []) = some (σm, esm) ∧
      (∀ p : Addr, p.space = .global 0 → σm.cell p = σ.cell p) ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
        σm.cell ((cfg.kShared bz bx by_).addrAt [i.val, d.val]) =
          floatCell .fp16 (some (k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩)))) ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
        σm.cell ((cfg.vShared bz bx by_).addrAt [i.val, d.val]) =
          floatCell .fp16 (some (v (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d, ⟨⟩)))) ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
        σm.cell ((cfg.dvFrag bz bx by_).addrAt [i.val, d.val]) =
          floatCell .fp32 (some (Finset.univ.sum fun r : Fin m =>
            Finset.univ.sum fun j : Fin cfg.blockN =>
              let qIdx : Fin cfg.T := ⟨(r.val + st) * cfg.blockN + j.val, by
                have hr : r.val + st < cfg.qBlocks := by omega
                have hmul : (r.val + st + 1) * cfg.blockN ≤ cfg.qBlocks * cfg.blockN :=
                  Nat.mul_le_mul_right cfg.blockN hr
                rw [Nat.add_mul, Nat.one_mul, cfg.hQDiv] at hmul; have := j.isLt; omega⟩
              bwdPVal isCausal q k lseNat bz bx qIdx ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ *
                dO (bz, bx, qIdx, d, ⟨⟩)))) ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
        σm.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) =
          floatCell .fp32 (some (Finset.univ.sum fun r : Fin m =>
            Finset.univ.sum fun j : Fin cfg.blockN =>
              let qIdx : Fin cfg.T := ⟨(r.val + st) * cfg.blockN + j.val, by
                have hr : r.val + st < cfg.qBlocks := by omega
                have hmul : (r.val + st + 1) * cfg.blockN ≤ cfg.qBlocks * cfg.blockN :=
                  Nat.mul_le_mul_right cfg.blockN hr
                rw [Nat.add_mul, Nat.one_mul, cfg.hQDiv] at hmul; have := j.isLt; omega⟩
              (bwdDSVal isCausal q k v dO lseNat deltaFn bz bx qIdx ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ *
                defaultScale cfg.D) * q (bz, bx, qIdx, d, ⟨⟩)))) ∧
      (∀ e ∈ esm, IsFp32AtomicAdd e) ∧
      (∀ e ∈ esm, match e.event with
        | .access .update p _ => p.space = .global 0 ∧ p.region = ⟨"dQ"⟩
        | _ => False) ∧
      (∀ (b' : Fin cfg.B) (h' : Fin cfg.H) (s' : Fin cfg.T) (d' : Fin cfg.D),
        (esm.map (atomicAddPayloadAt (global4DAddr cfg.H cfg.T cfg.D "dQ" b'.val h'.val s'.val d'.val))).sum =
          if b' = bz ∧ h' = bx ∧ st * cfg.blockN ≤ s'.val ∧ s'.val < (st + m) * cfg.blockN then
            defaultScale cfg.D * Finset.univ.sum fun i : Fin cfg.blockM =>
              bwdDSVal isCausal q k v dO lseNat deltaFn bz bx s' ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ *
                k (bz, bx, ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩, d', ⟨⟩)
          else 0) := by
    intro m hm
    induction m with
    | zero =>
      refine ⟨σ4, [], rfl, hGlob4, hKS4, hVS4,
        fun i d => by simp [hDV4 i d],
        fun i d => by simp [hDK4 i d],
        fun _ h => by simp at h, fun _ h => by simp at h,
        fun b' h' s' d' => by simp⟩
    | succ m ih =>
      obtain ⟨σm, esm, hfoldm, hglobm, hKSm, hVSm, hDVm, hDKm, hfp32m, hdQm, hpaym⟩ :=
        ih (Nat.le_of_succ_le hm)
      have hInm : BwdInputsLoaded cfg σm q k v dO lseNat deltaFn :=
        ⟨fun b h s d => (hglobm _ rfl).trans (hIn.1 b h s d),
         fun b h s d => (hglobm _ rfl).trans (hIn.2.1 b h s d),
         fun b h s d => (hglobm _ rfl).trans (hIn.2.2.1 b h s d),
         fun b h s d => (hglobm _ rfl).trans (hIn.2.2.2.1 b h s d),
         fun b h s => (hglobm _ rfl).trans (hIn.2.2.2.2.1 b h s),
         fun b h s => (hglobm _ rfl).trans (hIn.2.2.2.2.2 b h s)⟩
      let kBlk : Fin cfg.qBlocks := ⟨m + st, by omega⟩
      obtain ⟨σs, ess, hsteps, hglobs, hKSs, hVSs, hDVs, hDKs, hfp32s, hdQs, hpays⟩ :=
        bwd_loopStep_correct cfg isCausal bz bx by_ q k v dO lseNat deltaFn kBlk σm hInm hKSm hVSm _ _ hDVm hDKm
      refine ⟨σs, esm ++ ess, ?_,
        fun p hp => (hglobs p hp).trans (hglobm p hp),
        fun i d => (hKSs i d).trans (hKSm i d),
        fun i d => (hVSs i d).trans (hVSm i d),
        ?_, ?_,
        fun e he => (List.mem_append.1 he).elim (hfp32m e) (hfp32s e),
        fun e he => (List.mem_append.1 he).elim (hdQm e) (hdQs e),
        ?_⟩
      · rw [List.range_succ, List.map_append, List.foldlM_append, hfoldm]
        simp only [List.map_singleton, List.foldlM_cons, List.foldlM_nil, Option.bind_eq_bind,
          Option.bind_some]
        rw [show m + st = kBlk.val from rfl, hsteps]; rfl
      · intro i d
        rw [hDVs i d, Fin.sum_univ_castSucc]
        rfl
      · intro i d
        rw [hDKs i d, Fin.sum_univ_castSucc]
        rfl
      · intro b' h' s' d'
        rw [List.map_append, List.sum_append, hpaym b' h' s' d', hpays b' h' s' d']
        simp only [kBlk]
        have hmul1 : (m + st) * cfg.blockN = (st + m) * cfg.blockN := by ring
        have hmul2 : (m + st + 1) * cfg.blockN = (st + (m + 1)) * cfg.blockN := by ring
        rw [hmul1, hmul2]
        by_cases hbh : b' = bz ∧ h' = bx
        · obtain ⟨rfl, rfl⟩ := hbh
          by_cases hlo : st * cfg.blockN ≤ s'.val
          · by_cases hmid : s'.val < (st + m) * cfg.blockN
            · have hlt2 : s'.val < (st + (m + 1)) * cfg.blockN := by
                have : (st + m) * cfg.blockN ≤ (st + (m + 1)) * cfg.blockN :=
                  Nat.mul_le_mul_right cfg.blockN (by omega)
                omega
              have hnotlo : ¬ (st + m) * cfg.blockN ≤ s'.val := by omega
              simp [hlo, hmid, hlt2, hnotlo]
            · by_cases hhi : s'.val < (st + (m + 1)) * cfg.blockN
              · have hge : (st + m) * cfg.blockN ≤ s'.val := by omega
                simp [hlo, hmid, hhi, hge]
              · simp [hlo, hmid, hhi]
          · have hnotge : ¬ (st + m) * cfg.blockN ≤ s'.val := by
              have : st * cfg.blockN ≤ (st + m) * cfg.blockN := Nat.mul_le_mul_right cfg.blockN (by omega)
              omega
            simp [hlo, hnotge]
        · rw [if_neg (fun h => hbh ⟨h.1, h.2.1⟩), if_neg (fun h => hbh ⟨h.1, h.2.1⟩),
            if_neg (fun h => hbh ⟨h.1, h.2.1⟩), add_zero]
  obtain ⟨σL, esL, hfoldL, hglobL, _, _, hDVL, hDKL, hfp32L, hdQL, hpayL⟩ :=
    hloop (cfg.qBlocks - st) (le_refl _)
  -- Epilogue: copy dv → dv_shared, dk → dk_shared, dv_shared → dV, dk_shared → dK
  obtain ⟨σ5, h5⟩ : ∃ s, (copyContract .triv ag (cfg.dvFrag bz bx by_) (cfg.dvShared bz bx by_)).run σL = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.fragment c) (.shared c) (by simp [copySpace]) (by simp [copySpace]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, castDType, dense2D]) (Or.inl (by simp)))⟩
  obtain ⟨σ6, h6⟩ : ∃ s, (copyContract .triv ag (cfg.dkFrag bz bx by_) (cfg.dkShared bz bx by_)).run σ5 = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.fragment c) (.shared c) (by simp [copySpace]) (by simp [copySpace]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, castDType, dense2D]) (Or.inl (by simp)))⟩
  obtain ⟨σ7, h7⟩ : ∃ s, (copyContract .triv ag (cfg.dvShared bz bx by_) (cfg.kvGlobalTile "dV" bz bx by_)).run σ6 = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.shared c) (.global 0) (by simp [copySpace]) (by simp [copySpace, c, BwdConfig.cta]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, dense2D]) (Or.inl (by simp)))⟩
  obtain ⟨σ8, h8⟩ : ∃ s, (copyContract .triv ag (cfg.dkShared bz bx by_) (cfg.kvGlobalTile "dK" bz bx by_)).run σ7 = some s :=
    ⟨_, (copyContract .triv ag _ _).run_eq_some_of_pre (bwd_copyAdmits_dense2D ag c rfl
      (.shared c) (.global 0) (by simp [copySpace]) (by simp [copySpace, c, BwdConfig.cta]) _ _ _ _ _ _ _ _
      (by simp [copyDTypes, dense2D]) (Or.inl (by simp)))⟩
  have hrun : runBwdCTA cfg isCausal bz bx by_ σ = some (σ8, esL) := by
    unfold runBwdCTA
    dsimp only
    rw [show cfg.agent bz bx by_ = ag from rfl]
    simp only [Option.bind_eq_bind, h1, h2, h3, h4, Option.bind_some]
    rw [show cfg.loopRange isCausal by_ = (List.range (cfg.qBlocks - st)).map (· + st) from rfl]
    change (List.foldlM
        (fun (acc : DistState × List Emission) k => do
          let (s', es') ← runBwdLoopStep cfg isCausal bz bx by_ k acc.1
          pure (s', acc.2 ++ es'))
        (σ4, []) ((List.range (cfg.qBlocks - st)).map (· + st))).bind _ = _
    rw [hfoldL]
    simp only [Option.bind_some, h5, h6, h7, h8]
    rfl
  -- Helper: skipped blocks k < st have bwdPVal = 0 and bwdDSVal = 0
  have hskip_zero : ∀ (qIdx : Fin cfg.T) (i : Fin cfg.blockM),
      qIdx.val < st * cfg.blockN →
      bwdPVal isCausal q k lseNat bz bx qIdx ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩ = 0 := by
    intro qIdx i hqLt
    cases hc : isCausal
    · simp [st, BwdConfig.loopStart, hc] at hqLt
    · have hst_eq : st = cfg.causalLoopStart by_ := by simp [st, BwdConfig.loopStart, hc]
      rw [hst_eq] at hqLt
      have hdiv : qIdx.val / cfg.blockN < cfg.causalLoopStart by_ :=
        Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hqLt)
      have hlt := cfg.causal_bwd_loop_start_skip by_ (i := i.val) hdiv (Nat.mod_lt qIdx.val cfg.hBN)
      have hdm : (qIdx.val / cfg.blockN) * cfg.blockN + qIdx.val % cfg.blockN = qIdx.val := by
        simpa [Nat.mul_comm] using Nat.div_add_mod qIdx.val cfg.blockN
      rw [hdm] at hlt
      unfold bwdPVal probabilityMasked bwdVisible
      have hnotle : ¬ (by_.val * cfg.blockM + i.val ≤ qIdx.val) := by omega
      simp [decide_eq_false hnotle]
  -- Helper: sum over Fin (qBlocks - st) × Fin blockN equals sum over Fin T
  have hsum_eq_full : ∀ (f : Fin cfg.T → ℝ) (i : Fin cfg.blockM),
      (∀ qIdx : Fin cfg.T, qIdx.val < st * cfg.blockN → f qIdx = 0) →
      (Finset.univ.sum fun r : Fin (cfg.qBlocks - st) =>
        Finset.univ.sum fun j : Fin cfg.blockN =>
          f ⟨(r.val + st) * cfg.blockN + j.val, by
            have hr : r.val + st < cfg.qBlocks := by omega
            have hmul : (r.val + st + 1) * cfg.blockN ≤ cfg.qBlocks * cfg.blockN :=
              Nat.mul_le_mul_right cfg.blockN hr
            rw [Nat.add_mul, Nat.one_mul, cfg.hQDiv] at hmul; have := j.isLt; omega⟩) =
      Finset.univ.sum f := by
    intro f i hzero
    -- Reindex Fin T via Fin qBlocks × Fin blockN
    let e : Fin cfg.qBlocks × Fin cfg.blockN ≃ Fin cfg.T :=
      finProdFinEquiv.trans (finCongr cfg.hQDiv)
    have heval : ∀ (kBlk : Fin cfg.qBlocks) (j : Fin cfg.blockN),
        (e (kBlk, j)).val = kBlk.val * cfg.blockN + j.val := fun kBlk j => by
      simp [e, finProdFinEquiv]; ring
    rw [← Equiv.sum_comp e f, Fintype.sum_prod_type]
    -- Split Fin qBlocks into < st and ≥ st
    let g : Fin cfg.qBlocks → ℝ := fun kBlk => Finset.univ.sum fun j : Fin cfg.blockN => f (e (kBlk, j))
    have hsplit : (Finset.univ.sum g) =
        Finset.univ.sum fun r : Fin (cfg.qBlocks - st) => g ⟨r.val + st, by omega⟩ := by
      have hfin_eq : (Finset.univ : Finset (Fin cfg.qBlocks)) =
          (Finset.univ.filter fun kBlk : Fin cfg.qBlocks => kBlk.val < st) ∪
          (Finset.univ.filter fun kBlk : Fin cfg.qBlocks => st ≤ kBlk.val) := by
        ext x; simp [Nat.lt_or_ge]
      rw [hfin_eq, Finset.sum_union (Finset.disjoint_filter.2 (fun _ _ h1 h2 => by omega))]
      have hlow : (Finset.univ.filter fun kBlk : Fin cfg.qBlocks => kBlk.val < st).sum g = 0 := by
        apply Finset.sum_eq_zero; intro kBlk hk
        have hkLt : kBlk.val < st := (Finset.mem_filter.1 hk).2
        apply Finset.sum_eq_zero; intro j _
        apply hzero
        rw [heval]
        have hmul : (kBlk.val + 1) * cfg.blockN ≤ st * cfg.blockN := Nat.mul_le_mul_right cfg.blockN hkLt
        rw [Nat.add_mul, Nat.one_mul] at hmul; have := j.isLt; omega
      rw [hlow, zero_add]
      symm
      refine Finset.sum_nbij (fun r : Fin (cfg.qBlocks - st) => (⟨r.val + st, by omega⟩ : Fin cfg.qBlocks))
        (fun r _ => Finset.mem_filter.2 ⟨Finset.mem_univ _, by dsimp; omega⟩)
        (fun a _ b _ h => Fin.ext (by have := congrArg Fin.val h; dsimp at this; omega))
        (fun y hy => ⟨⟨y.val - st, by have := (Finset.mem_filter.1 hy).2; have := y.isLt; omega⟩,
          Finset.mem_univ _, Fin.ext (by have := (Finset.mem_filter.1 hy).2; dsimp; omega)⟩)
        (fun _ _ => rfl)
    rw [hsplit]
    apply Finset.sum_congr rfl; intro r _
    apply Finset.sum_congr rfl; intro j _
    congr 1; exact Fin.ext (heval ⟨r.val + st, by omega⟩ j).symm
  refine ⟨σ8, esL, hrun, ?_, hfp32L, hdQL, ?_, ?_⟩
  · -- dV and dK values
    intro i d
    let keyIdx : Fin cfg.T := ⟨by_.val * cfg.blockM + i.val, hKeyLt i⟩
    -- dV
    have hdv_s5 : σ5.cell ((cfg.dvShared bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp16 (some (Finset.univ.sum fun qIdx : Fin cfg.T =>
          bwdPVal isCausal q k lseNat bz bx qIdx keyIdx * dO (bz, bx, qIdx, d, ⟨⟩))) := by
      have hrd := copy_read_store_idx ag (sf := .fp32) (df := .fp16) rfl rfl rfl h5
        (idx := [i.val, d.val])
        (by simp [BwdConfig.dvFrag, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
        (by simp [BwdConfig.dvShared, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
      have hsum := hsum_eq_full (fun qIdx => bwdPVal isCausal q k lseNat bz bx qIdx keyIdx *
        dO (bz, bx, qIdx, d, ⟨⟩)) i (fun qIdx hq => by dsimp only [keyIdx]; rw [hskip_zero qIdx i hq, zero_mul])
      rw [hrd, hDVL i d, readFloat_floatCell, hsum]; rfl
    have hdv_g7 : σ7.cell (global4DAddr cfg.H cfg.T cfg.D "dV" bz.val bx.val keyIdx.val d.val) =
        floatCell .fp16 (some (Finset.univ.sum fun qIdx : Fin cfg.T =>
          bwdPVal isCausal q k lseNat bz bx qIdx keyIdx * dO (bz, bx, qIdx, d, ⟨⟩))) := by
      have hrd := copy_read_store_idx ag (sf := .fp16) (df := .fp16) rfl rfl rfl h7
        (idx := [i.val, d.val])
        (by simp [BwdConfig.dvShared, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
        (by simp [BwdConfig.kvGlobalTile, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
      have f6 : σ6.cell ((cfg.dvShared bz bx by_).addrAt [i.val, d.val]) =
          σ5.cell ((cfg.dvShared bz bx by_).addrAt [i.val, d.val]) :=
        copy_frame_not_mem .triv _ h6 (dense2D_not_mem_of_ne (Or.inr (by simp [BwdConfig.dvShared, dense2D, Expr.Region.addrAt])))
      have haddr : (cfg.kvGlobalTile "dV" bz bx by_).addrAt [i.val, d.val] =
          global4DAddr cfg.H cfg.T cfg.D "dV" bz.val bx.val keyIdx.val d.val := by
        simp only [BwdConfig.kvGlobalTile, addrAt_dense2D, global4DAddr, keyIdx]; congr 1; ring
      rw [← haddr, hrd, f6, hdv_s5, readFloat_floatCell]; rfl
    have hdv_g8 : σ8.cell (global4DAddr cfg.H cfg.T cfg.D "dV" bz.val bx.val keyIdx.val d.val) =
        σ7.cell (global4DAddr cfg.H cfg.T cfg.D "dV" bz.val bx.val keyIdx.val d.val) :=
      copy_frame_not_mem .triv _ h8 (dense2D_not_mem_of_ne (Or.inr (by simp [global4DAddr])))
    -- dK
    have hdk_s6 : σ6.cell ((cfg.dkShared bz bx by_).addrAt [i.val, d.val]) =
        floatCell .fp16 (some (defaultScale cfg.D * Finset.univ.sum fun qIdx : Fin cfg.T =>
          bwdDSVal isCausal q k v dO lseNat deltaFn bz bx qIdx keyIdx * q (bz, bx, qIdx, d, ⟨⟩))) := by
      have hrd := copy_read_store_idx ag (sf := .fp32) (df := .fp16) rfl rfl rfl h6
        (idx := [i.val, d.val])
        (by simp [BwdConfig.dkFrag, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
        (by simp [BwdConfig.dkShared, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
      have f5 : σ5.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) =
          σL.cell ((cfg.dkFrag bz bx by_).addrAt [i.val, d.val]) :=
        copy_frame_not_mem .triv _ h5 (dense2D_not_mem_of_ne (Or.inl (by simp [BwdConfig.dkFrag, dense2D, Expr.Region.addrAt])))
      have hsum := hsum_eq_full (fun qIdx =>
        (bwdDSVal isCausal q k v dO lseNat deltaFn bz bx qIdx keyIdx * defaultScale cfg.D) *
          q (bz, bx, qIdx, d, ⟨⟩)) i (fun qIdx hq => by
            dsimp only [keyIdx]; unfold bwdDSVal; rw [hskip_zero qIdx i hq]; ring)
      have hfac : (Finset.univ.sum fun qIdx : Fin cfg.T =>
          (bwdDSVal isCausal q k v dO lseNat deltaFn bz bx qIdx keyIdx * defaultScale cfg.D) *
            q (bz, bx, qIdx, d, ⟨⟩)) =
          defaultScale cfg.D * Finset.univ.sum fun qIdx : Fin cfg.T =>
            bwdDSVal isCausal q k v dO lseNat deltaFn bz bx qIdx keyIdx * q (bz, bx, qIdx, d, ⟨⟩) := by
        rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro _ _; ring
      rw [hrd, f5, hDKL i d, readFloat_floatCell, hsum, hfac]; rfl
    have hdk_g8 : σ8.cell (global4DAddr cfg.H cfg.T cfg.D "dK" bz.val bx.val keyIdx.val d.val) =
        floatCell .fp16 (some (defaultScale cfg.D * Finset.univ.sum fun qIdx : Fin cfg.T =>
          bwdDSVal isCausal q k v dO lseNat deltaFn bz bx qIdx keyIdx * q (bz, bx, qIdx, d, ⟨⟩))) := by
      have hrd := copy_read_store_idx ag (sf := .fp16) (df := .fp16) rfl rfl rfl h8
        (idx := [i.val, d.val])
        (by simp [BwdConfig.dkShared, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
        (by simp [BwdConfig.kvGlobalTile, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
      have f7 : σ7.cell ((cfg.dkShared bz bx by_).addrAt [i.val, d.val]) =
          σ6.cell ((cfg.dkShared bz bx by_).addrAt [i.val, d.val]) :=
        copy_frame_not_mem .triv _ h7 (dense2D_not_mem_of_ne (Or.inl (by simp [BwdConfig.dkShared, dense2D, Expr.Region.addrAt])))
      have haddr : (cfg.kvGlobalTile "dK" bz bx by_).addrAt [i.val, d.val] =
          global4DAddr cfg.H cfg.T cfg.D "dK" bz.val bx.val keyIdx.val d.val := by
        simp only [BwdConfig.kvGlobalTile, addrAt_dense2D, global4DAddr, keyIdx]; congr 1; ring
      rw [← haddr, hrd, f7, hdk_s6, readFloat_floatCell]; rfl
    exact ⟨hdv_g8.trans hdv_g7, hdk_g8⟩
  · -- Atomic-add dQ payload sum from this KV CTA
    intro b' h' s' d'
    rw [hpayL b' h' s' d']
    have htop : (st + (cfg.qBlocks - st)) * cfg.blockN = cfg.T := by
      rw [Nat.add_sub_of_le hst_le, cfg.hQDiv]
    rw [htop]
    by_cases hbh : b' = bz ∧ h' = bx
    · obtain ⟨rfl, rfl⟩ := hbh
      simp only [true_and, s'.isLt, and_true, ↓reduceIte]
      by_cases hlo : st * cfg.blockN ≤ s'.val
      · simp [hlo]
      · simp only [hlo, ↓reduceIte]
        symm
        rw [Finset.sum_eq_zero, mul_zero]
        intro i _
        unfold bwdDSVal
        rw [hskip_zero s' i (by omega)]
        ring
    · rw [if_neg (fun h => hbh ⟨h.1, h.2.1⟩), if_neg hbh]
  · -- Global frame outside dV and dK tiles
    intro p hsp hnotV hnotK
    have f8 : σ8.cell p = σ7.cell p := copy_frame_not_mem .triv _ h8 hnotK
    have f7 : σ7.cell p = σ6.cell p := copy_frame_not_mem .triv _ h7 hnotV
    have f6 : σ6.cell p = σ5.cell p := copy_frame_not_mem .triv _ h6 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    have f5 : σ5.cell p = σL.cell p := copy_frame_not_mem .triv _ h5 (dense2D_not_mem_of_ne (Or.inl (by simp [hsp])))
    exact f8.trans (f7.trans (f6.trans (f5.trans (hglobL p hsp))))

/-- Disjointness of `dV`/`dK` tiles across distinct KV CTAs. -/
private theorem bwd_kvTile_disjoint (cfg : BwdConfig) (nm : String)
    {bz1 bz2 : Fin cfg.B} {bx1 bx2 : Fin cfg.H} {by1 by2 : Fin cfg.kvBlocks}
    (hne : (bz1, bx1, by1) ≠ (bz2, bx2, by2)) :
    ∀ p ∈ (cfg.kvGlobalTile nm bz1 bx1 by1).cells,
      p ∉ (cfg.kvGlobalTile nm bz2 bx2 by2).cells := by
  intro p hp1 hp2
  obtain ⟨idx1, h1, rfl⟩ := (mem_cells_iff_idx _ _).1 hp1
  obtain ⟨idx2, h2, heq⟩ := (mem_cells_iff_idx _ _).1 hp2
  rcases idx1 with _ | ⟨i1, _ | ⟨d1, _ | _⟩⟩ <;> simp [BwdConfig.kvGlobalTile, dense2D,
    Expr.Region.extents, Expr.inBounds] at h1
  rcases idx2 with _ | ⟨i2, _ | ⟨d2, _ | _⟩⟩ <;> simp [BwdConfig.kvGlobalTile, dense2D,
    Expr.Region.extents, Expr.inBounds] at h2
  simp only [BwdConfig.kvGlobalTile, addrAt_dense2D] at heq
  have hoff := congrArg Addr.offset heq
  dsimp at hoff
  have hd1 := h1.2; have hd2 := h2.2
  have hrow1 : by1.val * cfg.blockM + i1 < cfg.T := by
    have hmul : (by1.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM := Nat.mul_le_mul_right cfg.blockM by1.isLt
    rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; omega
  have hrow2 : by2.val * cfg.blockM + i2 < cfg.T := by
    have hmul : (by2.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM := Nat.mul_le_mul_right cfg.blockM by2.isLt
    rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; omega
  have hlinD : ((bz1.val * cfg.H + bx1.val) * cfg.T + (by1.val * cfg.blockM + i1)) * cfg.D + d1 =
      ((bz2.val * cfg.H + bx2.val) * cfg.T + (by2.val * cfg.blockM + i2)) * cfg.D + d2 := by
    linarith [hoff]
  obtain ⟨hbase, _⟩ := nat_mul_add_inj hd1 hd2 hlinD
  obtain ⟨hbh, hki⟩ := nat_mul_add_inj hrow1 hrow2 hbase
  obtain ⟨hbz, hbx⟩ := nat_mul_add_inj bx1.isLt bx2.isLt hbh
  obtain ⟨hby, _⟩ := nat_mul_add_inj h1.1 h2.1 hki
  exact hne (by ext <;> assumption)

/-- **Stage 2 Whole-Grid + All-Permutations Atomic-Add Correctness (`flashattn_bwd`, general):**
Under ANY `Nodup` covering KV-CTA schedule, `runBwdGrid` completes, writes exact `.fp32` `dQ`,
`.fp16` `dK`, `.fp16` `dV`, preserves every global cell outside `{dQ, dK, dV}`, AND for EVERY
permutation `es'.Perm es` of the collected signed A5.6 `atomicRMW .add` emissions across all CTAs,
applying `es'` to the initial zeroed `dQ` state yields the exact same `.fp32` `dQ` cells! -/
theorem bwd_grid_correct_gen (cfg : BwdConfig) (isCausal : Bool)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseNat deltaFn : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks, p ∈ sched)
    (σ : DistState)
    (hIn : BwdInputsLoaded cfg σ q k v dO lseNat deltaFn)
    (hDQZero : ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
      σ.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
        floatCell .fp32 (some 0)) :
    ∃ σFinal es, runBwdGrid cfg isCausal sched σ = some (σFinal, es) ∧
      (∀ e ∈ es, IsFp32AtomicAdd e) ∧
      (∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
          floatCell .fp32 (some (defaultScale cfg.D * Finset.univ.sum fun keyIdx : Fin cfg.T =>
            bwdDSVal isCausal q k v dO lseNat deltaFn b h s keyIdx *
              k (b, h, keyIdx, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dK" b.val h.val s.val d.val) =
          floatCell .fp16 (some (defaultScale cfg.D * Finset.univ.sum fun qIdx : Fin cfg.T =>
            bwdDSVal isCausal q k v dO lseNat deltaFn b h qIdx s *
              q (b, h, qIdx, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dV" b.val h.val s.val d.val) =
          floatCell .fp16 (some (Finset.univ.sum fun qIdx : Fin cfg.T =>
            bwdPVal isCausal q k lseNat b h qIdx s *
              dO (b, h, qIdx, d, ⟨⟩)))) ∧
      (∀ es', es'.Perm es → ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        (applyEmissions es' σ).cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
          floatCell .fp32 (some (defaultScale cfg.D * Finset.univ.sum fun keyIdx : Fin cfg.T =>
            bwdDSVal isCausal q k v dO lseNat deltaFn b h s keyIdx *
              k (b, h, keyIdx, d, ⟨⟩)))) ∧
      (∀ p : Addr, p.space = .global 0 →
        p.region ≠ ⟨"dQ"⟩ → p.region ≠ ⟨"dK"⟩ → p.region ≠ ⟨"dV"⟩ →
        σFinal.cell p = σ.cell p) := by
  suffices hsub : ∀ (L : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks)), L.Nodup →
      ∃ σL esL, runBwdGrid cfg isCausal L σ = some (σL, esL) ∧
        (∀ e ∈ esL, IsFp32AtomicAdd e) ∧
        (∀ e ∈ esL, match e.event with
          | .access .update p _ => p.space = .global 0 ∧ p.region = ⟨"dQ"⟩
          | _ => False) ∧
        (∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
          let p := global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val
          σL.cell p = (applyEmissions esL σ).cell p ∧
          (esL.map (atomicAddPayloadAt p)).sum =
            (L.map fun c =>
              if b = c.1 ∧ h = c.2.1 then
                defaultScale cfg.D * Finset.univ.sum fun i : Fin cfg.blockM =>
                  let keyIdx : Fin cfg.T := ⟨c.2.2.val * cfg.blockM + i.val, by
                    have hmul : (c.2.2.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
                      Nat.mul_le_mul_right cfg.blockM c.2.2.isLt
                    rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
                  bwdDSVal isCausal q k v dO lseNat deltaFn b h s keyIdx *
                    k (b, h, keyIdx, d, ⟨⟩)
              else 0).sum) ∧
        (∀ c ∈ L, ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
          let keyIdx : Fin cfg.T := ⟨c.2.2.val * cfg.blockM + i.val, by
            have hmul : (c.2.2.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
              Nat.mul_le_mul_right cfg.blockM c.2.2.isLt
            rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
          σL.cell (global4DAddr cfg.H cfg.T cfg.D "dV" c.1.val c.2.1.val keyIdx.val d.val) =
            floatCell .fp16 (some (Finset.univ.sum fun qIdx : Fin cfg.T =>
              bwdPVal isCausal q k lseNat c.1 c.2.1 qIdx keyIdx * dO (c.1, c.2.1, qIdx, d, ⟨⟩))) ∧
          σL.cell (global4DAddr cfg.H cfg.T cfg.D "dK" c.1.val c.2.1.val keyIdx.val d.val) =
            floatCell .fp16 (some (defaultScale cfg.D * Finset.univ.sum fun qIdx : Fin cfg.T =>
              bwdDSVal isCausal q k v dO lseNat deltaFn c.1 c.2.1 qIdx keyIdx *
                q (c.1, c.2.1, qIdx, d, ⟨⟩)))) ∧
        (∀ p : Addr, p.space = .global 0 →
          p.region ≠ ⟨"dQ"⟩ → p.region ≠ ⟨"dK"⟩ → p.region ≠ ⟨"dV"⟩ →
          σL.cell p = σ.cell p) by
    obtain ⟨σFinal, es, hrun, hfp32, _, hdQ, hKV, hframe⟩ := hsub sched hnd
    have hsumDQ : ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        (es.map (atomicAddPayloadAt (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val))).sum =
          defaultScale cfg.D * Finset.univ.sum fun keyIdx : Fin cfg.T =>
            bwdDSVal isCausal q k v dO lseNat deltaFn b h s keyIdx * k (b, h, keyIdx, d, ⟨⟩) := by
      intro b h s d
      rw [(hdQ b h s d).2]
      -- Convert Nodup covering List sum to Finset.univ sum
      have htoFinset : sched.toFinset = Finset.univ := by
        ext x; simp [hcov x]
      rw [← List.sum_toFinset _ hnd, htoFinset]
      -- Split triple Finset sum over (B × H × kvBlocks)
      have hprod : (Finset.univ.sum fun c : Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks =>
          if b = c.1 ∧ h = c.2.1 then
            defaultScale cfg.D * Finset.univ.sum fun i : Fin cfg.blockM =>
              let keyIdx : Fin cfg.T := ⟨c.2.2.val * cfg.blockM + i.val, by
                have hmul : (c.2.2.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
                  Nat.mul_le_mul_right cfg.blockM c.2.2.isLt
                rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
              bwdDSVal isCausal q k v dO lseNat deltaFn b h s keyIdx * k (b, h, keyIdx, d, ⟨⟩)
          else 0) =
          Finset.univ.sum fun by_ : Fin cfg.kvBlocks =>
            defaultScale cfg.D * Finset.univ.sum fun i : Fin cfg.blockM =>
              let keyIdx : Fin cfg.T := ⟨by_.val * cfg.blockM + i.val, by
                have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
                  Nat.mul_le_mul_right cfg.blockM by_.isLt
                rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
              bwdDSVal isCausal q k v dO lseNat deltaFn b h s keyIdx * k (b, h, keyIdx, d, ⟨⟩) := by
        rw [Fintype.sum_prod_type]
        rw [Finset.sum_eq_single b]
        · rw [Fintype.sum_prod_type]
          rw [Finset.sum_eq_single h]
          · simp
          · intro h' _ hne; apply Finset.sum_eq_zero; intro _ _; simp [Ne.symm hne]
          · intro hc; exact absurd (Finset.mem_univ _) hc
        · intro b' _ hne; apply Finset.sum_eq_zero; intro _ _; simp [Ne.symm hne]
        · intro hc; exact absurd (Finset.mem_univ _) hc
      rw [hprod, ← Finset.mul_sum]
      congr 1
      let e : Fin cfg.kvBlocks × Fin cfg.blockM ≃ Fin cfg.T :=
        finProdFinEquiv.trans (finCongr cfg.hKVDiv)
      rw [← Equiv.sum_comp e, Fintype.sum_prod_type]
      apply Finset.sum_congr rfl; intro by_ _
      apply Finset.sum_congr rfl; intro i _
      have hev : (e (by_, i)).val = by_.val * cfg.blockM + i.val := by
        simp [e, finProdFinEquiv]; ring
      have hfin : (⟨by_.val * cfg.blockM + i.val, by
          have hmul : (by_.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
            Nat.mul_le_mul_right cfg.blockM by_.isLt
          rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩ : Fin cfg.T) =
          e (by_, i) := Fin.ext hev.symm
      rw [hfin]
    have happly : ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        (applyEmissions es σ).cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
          floatCell .fp32 (some (defaultScale cfg.D * Finset.univ.sum fun keyIdx : Fin cfg.T =>
            bwdDSVal isCausal q k v dO lseNat deltaFn b h s keyIdx * k (b, h, keyIdx, d, ⟨⟩))) := by
      intro b h s d
      rw [applyEmissions_cell_fp32 hfp32 σ _ 0 (hDQZero b h s d), hsumDQ b h s d, zero_add]
    refine ⟨σFinal, es, hrun, hfp32, ?_, ?_, hframe⟩
    · intro b h s d
      have hbyLt : s.val / cfg.blockM < cfg.kvBlocks := by
        have hs : s.val < cfg.blockM * cfg.kvBlocks := by rw [Nat.mul_comm, cfg.hKVDiv]; exact s.isLt
        exact Nat.div_lt_of_lt_mul hs
      let by_ : Fin cfg.kvBlocks := ⟨s.val / cfg.blockM, hbyLt⟩
      let i : Fin cfg.blockM := ⟨s.val % cfg.blockM, Nat.mod_lt _ cfg.hBM⟩
      have hrow : by_.val * cfg.blockM + i.val = s.val := by
        simpa [by_, i, Nat.mul_comm] using Nat.div_add_mod s.val cfg.blockM
      have hfin : (⟨by_.val * cfg.blockM + i.val, by omega⟩ : Fin cfg.T) = s := Fin.ext hrow
      have hkv := hKV (b, h, by_) (hcov (b, h, by_)) i d
      dsimp only at hkv
      refine ⟨(hdQ b h s d).1.trans (happly b h s d), ?_, ?_⟩
      · simpa [hfin, hrow] using hkv.2
      · simpa [hfin, hrow] using hkv.1
    · intro es' hperm b h s d
      rw [applyEmissions_perm hperm hfp32 σ]
      exact happly b h s d
  -- Induction on L
  intro L hLnd
  induction L using List.reverseRecOn with
  | nil =>
    exact ⟨σ, [], rfl, fun _ h => by simp at h, fun _ h => by simp at h,
      fun _ _ _ _ => ⟨rfl, rfl⟩, fun _ h => by simp at h, fun _ _ _ _ _ => rfl⟩
  | append_singleton L c ih =>
    have hLnd' : L.Nodup := (List.nodup_append.1 hLnd).1
    have hnotmem : c ∉ L := fun hc => (List.nodup_append.1 hLnd).2.2 c hc c (by simp) rfl
    obtain ⟨σL, esL, hrunL, hfp32L, hdQL, hDQ_L, hKV_L, hframeL⟩ := ih hLnd'
    have hInL : BwdInputsLoaded cfg σL q k v dO lseNat deltaFn :=
      ⟨fun b h s d => (hframeL _ rfl (by simp [global4DAddr]) (by simp [global4DAddr]) (by simp [global4DAddr])).trans (hIn.1 b h s d),
       fun b h s d => (hframeL _ rfl (by simp [global4DAddr]) (by simp [global4DAddr]) (by simp [global4DAddr])).trans (hIn.2.1 b h s d),
       fun b h s d => (hframeL _ rfl (by simp [global4DAddr]) (by simp [global4DAddr]) (by simp [global4DAddr])).trans (hIn.2.2.1 b h s d),
       fun b h s d => (hframeL _ rfl (by simp [global4DAddr]) (by simp [global4DAddr]) (by simp [global4DAddr])).trans (hIn.2.2.2.1 b h s d),
       fun b h s => (hframeL _ rfl (by simp [global3DAddr]) (by simp [global3DAddr]) (by simp [global3DAddr])).trans (hIn.2.2.2.2.1 b h s),
       fun b h s => (hframeL _ rfl (by simp [global3DAddr]) (by simp [global3DAddr]) (by simp [global3DAddr])).trans (hIn.2.2.2.2.2 b h s)⟩
    obtain ⟨σC, esC, hrunC, hKVC, hfp32C, hdQC, hpayC, hframeC⟩ :=
      bwd_cta_correct_gen cfg isCausal c.1 c.2.1 c.2.2 q k v dO lseNat deltaFn σL hInL
    let σNext := applyEmissions esC σC
    refine ⟨σNext, esL ++ esC, ?_,
      fun e he => (List.mem_append.1 he).elim (hfp32L e) (hfp32C e),
      fun e he => (List.mem_append.1 he).elim (hdQL e) (hdQC e),
      ?_, ?_, ?_⟩
    · unfold runBwdGrid at hrunL ⊢
      rw [List.foldlM_append, hrunL]
      simp only [List.foldlM_cons, List.foldlM_nil, Option.bind_eq_bind, Option.bind_some]
      rw [hrunC]; rfl
    · intro b h s d
      let p := global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val
      have hC_dQ : σC.cell p = σL.cell p :=
        hframeC p rfl
          (dense2D_not_mem_of_ne (Or.inr (by simp [p, global4DAddr])))
          (dense2D_not_mem_of_ne (Or.inr (by simp [p, global4DAddr])))
      have hcell_eq : σNext.cell p = (applyEmissions (esL ++ esC) σ).cell p := by
        rw [applyEmissions_append]
        have h1 : σNext.cell p = floatCell .fp32 (some (0 + (esL.map (atomicAddPayloadAt p)).sum +
            (esC.map (atomicAddPayloadAt p)).sum)) := by
          have hσC_p : σC.cell p = floatCell .fp32 (some (0 + (esL.map (atomicAddPayloadAt p)).sum)) := by
            rw [hC_dQ, (hDQ_L b h s d).1, applyEmissions_cell_fp32 hfp32L σ p 0 (hDQZero b h s d)]
          exact applyEmissions_cell_fp32 hfp32C σC p _ hσC_p
        have h2 : (applyEmissions esC (applyEmissions esL σ)).cell p =
            floatCell .fp32 (some (0 + (esL.map (atomicAddPayloadAt p)).sum +
              (esC.map (atomicAddPayloadAt p)).sum)) :=
          applyEmissions_cell_fp32 hfp32C (applyEmissions esL σ) p _
            (applyEmissions_cell_fp32 hfp32L σ p 0 (hDQZero b h s d))
        exact h1.trans h2.symm
      refine ⟨hcell_eq, ?_⟩
      rw [List.map_append, List.sum_append, (hDQ_L b h s d).2, hpayC b h s d,
        List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      by_cases hbh : b = c.1 ∧ h = c.2.1
      · obtain ⟨rfl, rfl⟩ := hbh; simp
      · simp [hbh]
    · intro p hp i d
      let keyIdx : Fin cfg.T := ⟨p.2.2.val * cfg.blockM + i.val, by
        have hmul : (p.2.2.val + 1) * cfg.blockM ≤ cfg.kvBlocks * cfg.blockM :=
          Nat.mul_le_mul_right cfg.blockM p.2.2.isLt
        rw [Nat.add_mul, Nat.one_mul, cfg.hKVDiv] at hmul; have := i.isLt; omega⟩
      have hEmFrameV : σNext.cell (global4DAddr cfg.H cfg.T cfg.D "dV" p.1.val p.2.1.val keyIdx.val d.val) =
          σC.cell (global4DAddr cfg.H cfg.T cfg.D "dV" p.1.val p.2.1.val keyIdx.val d.val) :=
        applyEmissions_cell_frame hfp32C σC _ (fun e he => by
          have hq := hdQC e he
          cases hev : e.event with
          | access ak a mo =>
            cases ak with
            | update =>
              simp only [hev] at hq ⊢
              intro heq
              have hreg := congrArg Addr.region heq
              rw [hq.2] at hreg
              simp [global4DAddr] at hreg
            | load => simp [hev] at hq
            | store => simp [hev] at hq
          | _ => simp [hev] at hq)
      have hEmFrameK : σNext.cell (global4DAddr cfg.H cfg.T cfg.D "dK" p.1.val p.2.1.val keyIdx.val d.val) =
          σC.cell (global4DAddr cfg.H cfg.T cfg.D "dK" p.1.val p.2.1.val keyIdx.val d.val) :=
        applyEmissions_cell_frame hfp32C σC _ (fun e he => by
          have hq := hdQC e he
          cases hev : e.event with
          | access ak a mo =>
            cases ak with
            | update =>
              simp only [hev] at hq ⊢
              intro heq
              have hreg := congrArg Addr.region heq
              rw [hq.2] at hreg
              simp [global4DAddr] at hreg
            | load => simp [hev] at hq
            | store => simp [hev] at hq
          | _ => simp [hev] at hq)
      dsimp only
      rw [hEmFrameV, hEmFrameK]
      rcases List.mem_append.1 hp with hpL | hpC
      · have hne : p ≠ c := fun h => hnotmem (h ▸ hpL)
        have hmemV : global4DAddr cfg.H cfg.T cfg.D "dV" p.1.val p.2.1.val keyIdx.val d.val ∈
            (cfg.kvGlobalTile "dV" p.1 p.2.1 p.2.2).cells := by
          rw [mem_cells_iff_idx]
          refine ⟨[i.val, d.val], by simp [BwdConfig.kvGlobalTile, dense2D,
            Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt], ?_⟩
          simp only [BwdConfig.kvGlobalTile, addrAt_dense2D, global4DAddr, keyIdx]; congr 1; ring
        have hmemK : global4DAddr cfg.H cfg.T cfg.D "dK" p.1.val p.2.1.val keyIdx.val d.val ∈
            (cfg.kvGlobalTile "dK" p.1 p.2.1 p.2.2).cells := by
          rw [mem_cells_iff_idx]
          refine ⟨[i.val, d.val], by simp [BwdConfig.kvGlobalTile, dense2D,
            Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt], ?_⟩
          simp only [BwdConfig.kvGlobalTile, addrAt_dense2D, global4DAddr, keyIdx]; congr 1; ring
        have hV := (hframeC _ rfl (bwd_kvTile_disjoint cfg "dV" hne _ hmemV)
          (dense2D_not_mem_of_ne (Or.inr (by simp [global4DAddr])))).trans
          (hKV_L p hpL i d).1
        have hK := (hframeC _ rfl
          (dense2D_not_mem_of_ne (Or.inr (by simp [global4DAddr])))
          (bwd_kvTile_disjoint cfg "dK" hne _ hmemK)).trans
          (hKV_L p hpL i d).2
        exact ⟨hV, hK⟩
      · have hpc : p = c := List.mem_singleton.1 hpC
        subst hpc; exact hKVC i d
    · intro p hsp hnotQ hnotK hnotV
      have hEm := applyEmissions_cell_frame hfp32C σC p (fun e he => by
        have hq := hdQC e he
        cases hev : e.event with
        | access ak a mo =>
          cases ak with
          | update =>
            simp only [hev] at hq ⊢
            intro heq; subst heq; exact hnotQ hq.2
          | load => simp [hev] at hq
          | store => simp [hev] at hq
        | _ => simp [hev] at hq)
      have hC := hframeC p hsp
        (dense2D_not_mem_of_ne (Or.inr hnotV))
        (dense2D_not_mem_of_ne (Or.inr hnotK))
      exact hEm.trans (hC.trans (hframeL p hsp hnotQ hnotK hnotV))

/-- **Main Causal Backward Theorem (Stage 2, `flashattn_bwd`, `is_causal = True`):**
When `Delta` holds `rowCorrectionMasked` (causal) and `lse` holds `lseBase2 lseNat`,
`runBwdGrid cfg true` produces exact `FA1Backward.attentionBackwardReal4DCausal` gradients
(`dQ` in `.fp32`, `dK` and `dV` in `.fp16`), is invariant under EVERY permutation of the
signed A5.6 `atomicRMW .add` emissions, and preserves all inputs and exterior global cells. -/
theorem tilelang_causal_backward_grid_correct (cfg : BwdConfig)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseNat : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks, p ∈ sched)
    (σ : DistState)
    (hIn : BwdInputsLoaded cfg σ q k v dO lseNat (fun (b, h, i, _) =>
      rowCorrectionMasked (fun i j => decide (j.val ≤ i.val))
        (sliceBH q b h) (sliceBH k b h) (sliceBH v b h) (sliceBH dO b h)
        (sliceBHLSE lseNat b h) (defaultScale cfg.D) i))
    (hDQZero : ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
      σ.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
        floatCell .fp32 (some 0)) :
    let bw := attentionBackwardReal4DCausal q k v dO lseNat (defaultScale cfg.D)
    ∃ σFinal es, runBwdGrid cfg true sched σ = some (σFinal, es) ∧
      (∀ e ∈ es, IsFp32AtomicAdd e) ∧
      (∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
          floatCell .fp32 (some (bw.dQ (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dK" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dK (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dV" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dV (b, h, s, d, ⟨⟩)))) ∧
      (∀ es', es'.Perm es → ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        (applyEmissions es' σ).cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
          floatCell .fp32 (some (bw.dQ (b, h, s, d, ⟨⟩)))) ∧
      (∀ p : Addr, p.space = .global 0 →
        p.region ≠ ⟨"dQ"⟩ → p.region ≠ ⟨"dK"⟩ → p.region ≠ ⟨"dV"⟩ →
        σFinal.cell p = σ.cell p) := by
  simpa [attentionBackwardReal4DCausal, attentionBackwardReal4DMasked,
    attentionBackwardRealMasked, dSMasked, bwdDSVal, bwdPVal, bwdVisible] using
    bwd_grid_correct_gen cfg true q k v dO lseNat _ sched hnd hcov σ hIn hDQZero

/-- **Non-Causal Backward Theorem (Stage 2, `flashattn_bwd`, `is_causal = False`):**
Running `runBwdGrid cfg false` with unmasked `rowCorrection` computes exact non-causal
`FA1Backward.attentionBackwardReal4D`. -/
theorem tilelang_noncausal_backward_grid_correct (cfg : BwdConfig)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseNat : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks, p ∈ sched)
    (σ : DistState)
    (hIn : BwdInputsLoaded cfg σ q k v dO lseNat (fun (b, h, i, _) =>
      rowCorrection (sliceBH q b h) (sliceBH k b h) (sliceBH v b h) (sliceBH dO b h)
        (sliceBHLSE lseNat b h) (defaultScale cfg.D) i))
    (hDQZero : ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
      σ.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
        floatCell .fp32 (some 0)) :
    let bw := attentionBackwardReal4D q k v dO lseNat (defaultScale cfg.D)
    ∃ σFinal es, runBwdGrid cfg false sched σ = some (σFinal, es) ∧
      (∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
          floatCell .fp32 (some (bw.dQ (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dK" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dK (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dV" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dV (b, h, s, d, ⟨⟩)))) := by
  obtain ⟨σFinal, es, hrun, _, hvals, _, _⟩ :=
    bwd_grid_correct_gen cfg false q k v dO lseNat _ sched hnd hcov σ hIn hDQZero
  refine ⟨σFinal, es, hrun, ?_⟩
  intro b h s d
  simpa [attentionBackwardReal4D, attentionBackwardReal, dS, bwdDSVal, bwdPVal,
    probabilityMasked, bwdVisible] using hvals b h s d

/-- **Negative Control Theorem 1 (Non-Causal Lookahead Disagrees with Causal Backward):**
Whenever non-causal `attentionBackwardReal4D.dQ` differs from causal `attentionBackwardReal4DCausal.dQ`
at `(b, h, s, d)`, running `runBwdGrid cfg false` strictly disagrees with the causal backward spec. -/
theorem noncausal_bwd_disagrees_with_causal (cfg : BwdConfig)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseCausal lseNonCausal : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks, p ∈ sched)
    (σNC : DistState)
    (hInNC : BwdInputsLoaded cfg σNC q k v dO lseNonCausal (fun (b, h, i, _) =>
      rowCorrection (sliceBH q b h) (sliceBH k b h) (sliceBH v b h) (sliceBH dO b h)
        (sliceBHLSE lseNonCausal b h) (defaultScale cfg.D) i))
    (hDQZero : ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
      σNC.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
        floatCell .fp32 (some 0))
    (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D)
    (hne : (attentionBackwardReal4D q k v dO lseNonCausal (defaultScale cfg.D)).dQ (b, h, s, d, ⟨⟩) ≠
      (attentionBackwardReal4DCausal q k v dO lseCausal (defaultScale cfg.D)).dQ (b, h, s, d, ⟨⟩)) :
    ∃ σFinal es, runBwdGrid cfg false sched σNC = some (σFinal, es) ∧
      σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) ≠
        floatCell .fp32 (some ((attentionBackwardReal4DCausal q k v dO lseCausal
          (defaultScale cfg.D)).dQ (b, h, s, d, ⟨⟩))) := by
  obtain ⟨σFinal, es, hrun, hvals⟩ :=
    tilelang_noncausal_backward_grid_correct cfg q k v dO lseNonCausal sched hnd hcov σNC hInNC hDQZero
  refine ⟨σFinal, es, hrun, ?_⟩
  rw [(hvals b h s d).1]
  intro heq
  apply hne
  have hrf := congrArg (readFloat .fp32) heq
  rw [readFloat_floatCell, readFloat_floatCell] at hrf
  exact Option.some.inj hrf

/-- **Negative Control Theorem 2 (Missing `Delta` / Skipping Preprocess Disagrees with Causal Backward):**
Running `runBwdGrid cfg true` with `Delta = 0` strictly disagrees with `attentionBackwardReal4DCausal`
whenever omitting `rowCorrectionMasked` changes `dQ`. -/
theorem zero_delta_disagrees_with_causal (cfg : BwdConfig)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseNat : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks, p ∈ sched)
    (σZeroDel : DistState)
    (hIn : BwdInputsLoaded cfg σZeroDel q k v dO lseNat (fun _ => 0))
    (hDQZero : ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
      σZeroDel.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
        floatCell .fp32 (some 0))
    (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D)
    (hne : (defaultScale cfg.D * Finset.univ.sum fun keyIdx : Fin cfg.T =>
        bwdDSVal true q k v dO lseNat (fun _ => 0) b h s keyIdx * k (b, h, keyIdx, d, ⟨⟩)) ≠
      (attentionBackwardReal4DCausal q k v dO lseNat (defaultScale cfg.D)).dQ (b, h, s, d, ⟨⟩)) :
    ∃ σFinal es, runBwdGrid cfg true sched σZeroDel = some (σFinal, es) ∧
      σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) ≠
        floatCell .fp32 (some ((attentionBackwardReal4DCausal q k v dO lseNat
          (defaultScale cfg.D)).dQ (b, h, s, d, ⟨⟩))) := by
  obtain ⟨σFinal, es, hrun, _, hvals, _, _⟩ :=
    bwd_grid_correct_gen cfg true q k v dO lseNat (fun _ => 0) sched hnd hcov σZeroDel hIn hDQZero
  refine ⟨σFinal, es, hrun, ?_⟩
  rw [(hvals b h s d).1]
  intro heq
  apply hne
  have hrf := congrArg (readFloat .fp32) heq
  rw [readFloat_floatCell, readFloat_floatCell] at hrf
  exact Option.some.inj hrf

/-! ### 7. Stage 3: `flashattn_bwd_postprocess` (`dQ : fp32 → dQ_out : fp16`) -/

/-- Launch and tiling geometry for `flashattn_bwd_postprocess` (`blk = 64` in upstream). -/
structure PostConfig where
  B : Nat
  H : Nat
  T : Nat
  D : Nat
  blk : Nat
  seqBlocks : Nat
  hB : 0 < B
  hH : 0 < H
  hT : 0 < T
  hD : 0 < D
  hBlk : 0 < blk
  hSeqDiv : seqBlocks * blk = T

namespace PostConfig

def cta (cfg : PostConfig) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.seqBlocks) : Cta :=
  ⟨0, [bz.val, by_.val, bx.val]⟩

def agent (cfg : PostConfig) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.seqBlocks) : Agent :=
  .cta (cfg.cta bz by_ bx)

def dqSrcTile (cfg : PostConfig) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.seqBlocks) :
    Expr.Region :=
  dense2D (.global 0) "dQ"
    (((bz.val * cfg.H + by_.val) * cfg.T + bx.val * cfg.blk) * cfg.D)
    cfg.blk cfg.D .fp32

def dqOutTile (cfg : PostConfig) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.seqBlocks) :
    Expr.Region :=
  dense2D (.global 0) "dQ_out"
    (((bz.val * cfg.H + by_.val) * cfg.T + bx.val * cfg.blk) * cfg.D)
    cfg.blk cfg.D .fp16

end PostConfig

/-- Complete CTA execution of `flashattn_bwd_postprocess` (erases `T.annotate_layout`,
runs signed A5.2 `copyContract .triv` casting `dQ` `.fp32` → `dQ_out` `.fp16`). -/
def runPostCTA (cfg : PostConfig) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.seqBlocks)
    (σ : DistState) : Option DistState :=
  (copyContract .triv (cfg.agent bz by_ bx) (cfg.dqSrcTile bz by_ bx) (cfg.dqOutTile bz by_ bx)).run σ

/-- Whole-grid execution of `flashattn_bwd_postprocess`. -/
def runPostGrid (cfg : PostConfig) (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks))
    (σ : DistState) : Option DistState :=
  sched.foldlM (fun s ⟨bz, by_, bx⟩ => runPostCTA cfg bz by_ bx s) σ

private theorem post_dqOutTile_disjoint (cfg : PostConfig)
    {bz1 bz2 : Fin cfg.B} {by1 by2 : Fin cfg.H} {bx1 bx2 : Fin cfg.seqBlocks}
    (hne : (bz1, by1, bx1) ≠ (bz2, by2, bx2)) :
    ∀ p ∈ (cfg.dqOutTile bz1 by1 bx1).cells, p ∉ (cfg.dqOutTile bz2 by2 bx2).cells := by
  intro p hp1 hp2
  obtain ⟨idx1, h1, rfl⟩ := (mem_cells_iff_idx _ _).1 hp1
  obtain ⟨idx2, h2, heq⟩ := (mem_cells_iff_idx _ _).1 hp2
  rcases idx1 with _ | ⟨i1, _ | ⟨d1, _ | _⟩⟩ <;> simp [PostConfig.dqOutTile, dense2D,
    Expr.Region.extents, Expr.inBounds] at h1
  rcases idx2 with _ | ⟨i2, _ | ⟨d2, _ | _⟩⟩ <;> simp [PostConfig.dqOutTile, dense2D,
    Expr.Region.extents, Expr.inBounds] at h2
  simp only [PostConfig.dqOutTile, addrAt_dense2D] at heq
  have hoff := congrArg Addr.offset heq
  dsimp at hoff
  have hd1 := h1.2; have hd2 := h2.2
  have hrow1 : bx1.val * cfg.blk + i1 < cfg.T := by
    have hmul : (bx1.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk := Nat.mul_le_mul_right cfg.blk bx1.isLt
    rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; omega
  have hrow2 : bx2.val * cfg.blk + i2 < cfg.T := by
    have hmul : (bx2.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk := Nat.mul_le_mul_right cfg.blk bx2.isLt
    rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; omega
  have hlinD : ((bz1.val * cfg.H + by1.val) * cfg.T + (bx1.val * cfg.blk + i1)) * cfg.D + d1 =
      ((bz2.val * cfg.H + by2.val) * cfg.T + (bx2.val * cfg.blk + i2)) * cfg.D + d2 := by
    linarith [hoff]
  obtain ⟨hbase, _⟩ := nat_mul_add_inj hd1 hd2 hlinD
  obtain ⟨hbh, hki⟩ := nat_mul_add_inj hrow1 hrow2 hbase
  obtain ⟨hbz, hby⟩ := nat_mul_add_inj by1.isLt by2.isLt hbh
  obtain ⟨hbx, _⟩ := nat_mul_add_inj h1.1 h2.1 hki
  exact hne (by ext <;> assumption)

/-- **Stage 3 Whole-Grid Correctness (`flashattn_bwd_postprocess`):**
Under any `Nodup` covering CTA schedule, `runPostGrid` casts `.fp32` `dQ` to `.fp16` `dQ_out`
with identical real values and preserves every global cell outside `"dQ_out"`. -/
theorem post_grid_correct (cfg : PostConfig)
    (dqTensor : Tensor cfg.B cfg.H cfg.T cfg.D)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks, p ∈ sched)
    (σ : DistState)
    (hDQ : Tensor4DLoaded "dQ" .fp32 σ dqTensor) :
    ∃ σFinal, runPostGrid cfg sched σ = some σFinal ∧
      Tensor4DLoaded "dQ_out" .fp16 σFinal dqTensor ∧
      (∀ p : Addr, p.space = .global 0 → p.region ≠ ⟨"dQ_out"⟩ → σFinal.cell p = σ.cell p) := by
  suffices hsub : ∀ (L : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks)), L.Nodup →
      ∃ σL, runPostGrid cfg L σ = some σL ∧
        (∀ p ∈ L, ∀ (i : Fin cfg.blk) (d : Fin cfg.D),
          let row : Fin cfg.T := ⟨p.2.2.val * cfg.blk + i.val, by
            have hmul : (p.2.2.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk :=
              Nat.mul_le_mul_right cfg.blk p.2.2.isLt
            rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; have := i.isLt; omega⟩
          σL.cell (global4DAddr cfg.H cfg.T cfg.D "dQ_out" p.1.val p.2.1.val row.val d.val) =
            floatCell .fp16 (some (dqTensor (p.1, p.2.1, row, d, ⟨⟩)))) ∧
        (∀ p : Addr, p.space = .global 0 → p.region ≠ ⟨"dQ_out"⟩ → σL.cell p = σ.cell p) by
    obtain ⟨σFinal, hrun, hout, hframe⟩ := hsub sched hnd
    refine ⟨σFinal, hrun, ?_, hframe⟩
    intro b h s d
    have hbxLt : s.val / cfg.blk < cfg.seqBlocks := by
      have hs : s.val < cfg.blk * cfg.seqBlocks := by rw [Nat.mul_comm, cfg.hSeqDiv]; exact s.isLt
      exact Nat.div_lt_of_lt_mul hs
    let bx : Fin cfg.seqBlocks := ⟨s.val / cfg.blk, hbxLt⟩
    let i : Fin cfg.blk := ⟨s.val % cfg.blk, Nat.mod_lt _ cfg.hBlk⟩
    have hrow : bx.val * cfg.blk + i.val = s.val := by
      simpa [bx, i, Nat.mul_comm] using Nat.div_add_mod s.val cfg.blk
    have hfin : (⟨bx.val * cfg.blk + i.val, by omega⟩ : Fin cfg.T) = s := Fin.ext hrow
    have hres := hout (b, h, bx) (hcov (b, h, bx)) i d
    dsimp only at hres
    simpa [hfin, hrow] using hres
  intro L hLnd
  induction L using List.reverseRecOn with
  | nil => exact ⟨σ, rfl, fun _ h => by simp at h, fun _ _ _ => rfl⟩
  | append_singleton L c ih =>
    have hLnd' : L.Nodup := (List.nodup_append.1 hLnd).1
    have hnotmem : c ∉ L := fun hc => (List.nodup_append.1 hLnd).2.2 c hc c (by simp) rfl
    obtain ⟨σL, hrunL, houtL, hframeL⟩ := ih hLnd'
    have hpre : copyAdmits (cfg.agent c.1 c.2.1 c.2.2) (cfg.dqSrcTile c.1 c.2.1 c.2.2)
        (cfg.dqOutTile c.1 c.2.1 c.2.2) = true :=
      bwd_copyAdmits_dense2D (cfg.agent c.1 c.2.1 c.2.2) (cfg.cta c.1 c.2.1 c.2.2) rfl
        (.global 0) (.global 0) (by simp [copySpace, PostConfig.cta]) (by simp [copySpace, PostConfig.cta])
        "dQ" "dQ_out" _ _ cfg.blk cfg.D .fp32 .fp16
        (by simp [copyDTypes, castDType, dense2D]) (Or.inr (by decide))
    obtain ⟨σ', hrunC⟩ : ∃ s, runPostCTA cfg c.1 c.2.1 c.2.2 σL = some s :=
      ⟨_, (copyContract .triv _ _ _).run_eq_some_of_pre hpre⟩
    refine ⟨σ', ?_, ?_, ?_⟩
    · unfold runPostGrid at hrunL ⊢
      rw [List.foldlM_append, hrunL]
      simpa using hrunC
    · intro p hp i d
      let row : Fin cfg.T := ⟨p.2.2.val * cfg.blk + i.val, by
        have hmul : (p.2.2.val + 1) * cfg.blk ≤ cfg.seqBlocks * cfg.blk :=
          Nat.mul_le_mul_right cfg.blk p.2.2.isLt
        rw [Nat.add_mul, Nat.one_mul, cfg.hSeqDiv] at hmul; have := i.isLt; omega⟩
      rcases List.mem_append.1 hp with hpL | hpC
      · have hne : p ≠ c := fun h => hnotmem (h ▸ hpL)
        have hmemP : global4DAddr cfg.H cfg.T cfg.D "dQ_out" p.1.val p.2.1.val row.val d.val ∈
            (cfg.dqOutTile p.1 p.2.1 p.2.2).cells := by
          rw [mem_cells_iff_idx]
          refine ⟨[i.val, d.val], by simp [PostConfig.dqOutTile, dense2D,
            Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt], ?_⟩
          simp only [PostConfig.dqOutTile, addrAt_dense2D, global4DAddr, row]; congr 1; ring
        have hfr := copy_frame_not_mem .triv _ hrunC (post_dqOutTile_disjoint cfg hne _ hmemP)
        exact hfr.trans (houtL p hpL i d)
      · have hpc : p = c := List.mem_singleton.1 hpC
        subst hpc
        have hrd := copy_read_store_idx (cfg.agent p.1 p.2.1 p.2.2)
          (sf := .fp32) (df := .fp16) rfl rfl rfl hrunC
          (idx := [i.val, d.val])
          (by simp [PostConfig.dqSrcTile, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
          (by simp [PostConfig.dqOutTile, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt])
        have haddrSrc : (cfg.dqSrcTile p.1 p.2.1 p.2.2).addrAt [i.val, d.val] =
            global4DAddr cfg.H cfg.T cfg.D "dQ" p.1.val p.2.1.val row.val d.val := by
          simp only [PostConfig.dqSrcTile, addrAt_dense2D, global4DAddr, row]; congr 1; ring
        have haddrDst : (cfg.dqOutTile p.1 p.2.1 p.2.2).addrAt [i.val, d.val] =
            global4DAddr cfg.H cfg.T cfg.D "dQ_out" p.1.val p.2.1.val row.val d.val := by
          simp only [PostConfig.dqOutTile, addrAt_dense2D, global4DAddr, row]; congr 1; ring
        have hcell : σL.cell ((cfg.dqSrcTile p.1 p.2.1 p.2.2).addrAt [i.val, d.val]) =
            floatCell .fp32 (some (dqTensor (p.1, p.2.1, row, d, ⟨⟩))) := by
          rw [haddrSrc, hframeL _ rfl (by simp [global4DAddr])]; exact hDQ p.1 p.2.1 row d
        dsimp only
        rw [← haddrDst, hrd, hcell, readFloat_floatCell]; rfl
    · intro p hsp hreg
      have hfr := copy_frame_not_mem .triv _ hrunC
        (dense2D_not_mem_of_ne (Or.inr hreg))
      exact hfr.trans (hframeL p hsp hreg)

/-! ### 8. Full 3-Stage Backward Pipeline (`preprocess` → `flashattn_bwd` → `postprocess`) -/

/-- Combined configuration for the full 3-stage `example_mha_bwd_bhsd.py` backward pipeline
(`flashattn_bwd_preprocess` → `flashattn_bwd` → `flashattn_bwd_postprocess`). -/
structure PipelineConfig where
  prep : PrepConfig
  bwd : BwdConfig
  post : PostConfig
  hB1 : prep.B = bwd.B
  hH1 : prep.H = bwd.H
  hT1 : prep.T = bwd.T
  hD1 : prep.D = bwd.D
  hB2 : post.B = bwd.B
  hH2 : post.H = bwd.H
  hT2 : post.T = bwd.T
  hD2 : post.D = bwd.D

/-- Full 3-stage backward execution matching `_attention.backward` in `example_mha_bwd_bhsd.py:259-281`. -/
def runBwdPipeline (cfg : PipelineConfig) (isCausal : Bool)
    (prepSched : List (Fin cfg.prep.B × Fin cfg.prep.H × Fin cfg.prep.seqBlocks))
    (bwdSched : List (Fin cfg.bwd.B × Fin cfg.bwd.H × Fin cfg.bwd.kvBlocks))
    (postSched : List (Fin cfg.post.B × Fin cfg.post.H × Fin cfg.post.seqBlocks))
    (σ : DistState) : Option (DistState × List Emission) := do
  let σ1 ← runPrepGrid cfg.prep prepSched σ
  let (σ2, es) ← runBwdGrid cfg.bwd isCausal bwdSched σ1
  let σ3 ← runPostGrid cfg.post postSched σ2
  pure (σ3, es)

/-- **End-to-End 3-Stage Causal Backward Correctness (`example_mha_bwd_bhsd.py`):**
Starting from `Q, K, V, O = Spec.sdpa q k v, dO, lse = lseBase2 (causalLseNat q k)` and zeroed
`dQ`, running Stage 1 (`flashattn_bwd_preprocess`), Stage 2 (`flashattn_bwd`, `is_causal = True`),
and Stage 3 (`flashattn_bwd_postprocess`) produces exact `.fp16` `dQ_out`, `dK`, `dV` (and `.fp32`
`dQ` and `Delta`) matching `FA1Backward.attentionBackwardReal4DCausal`, with full global frame
preservation outside `{Delta, dQ, dK, dV, dQ_out}`. -/
theorem pipeline_causal_backward_correct (cfg : PipelineConfig)
    (hB1 : cfg.prep.B = cfg.bwd.B := cfg.hB1)
    (hH1 : cfg.prep.H = cfg.bwd.H := cfg.hH1)
    (hT1 : cfg.prep.T = cfg.bwd.T := cfg.hT1)
    (hD1 : cfg.prep.D = cfg.bwd.D := cfg.hD1)
    (hB2 : cfg.post.B = cfg.bwd.B := cfg.hB2)
    (hH2 : cfg.post.H = cfg.bwd.H := cfg.hH2)
    (hT2 : cfg.post.T = cfg.bwd.T := cfg.hT2)
    (hD2 : cfg.post.D = cfg.bwd.D := cfg.hD2)
    (q k v dO : Tensor cfg.bwd.B cfg.bwd.H cfg.bwd.T cfg.bwd.D)
    (prepSched : List (Fin cfg.prep.B × Fin cfg.prep.H × Fin cfg.prep.seqBlocks))
    (bwdSched : List (Fin cfg.bwd.B × Fin cfg.bwd.H × Fin cfg.bwd.kvBlocks))
    (postSched : List (Fin cfg.post.B × Fin cfg.post.H × Fin cfg.post.seqBlocks))
    (hPrepNd : prepSched.Nodup) (hPrepCov : ∀ p, p ∈ prepSched)
    (hBwdNd : bwdSched.Nodup) (hBwdCov : ∀ p, p ∈ bwdSched)
    (hPostNd : postSched.Nodup) (hPostCov : ∀ p, p ∈ postSched)
    (σ : DistState)
    (hQ : Tensor4DLoaded "Q" .fp16 σ q)
    (hK : Tensor4DLoaded "K" .fp16 σ k)
    (hV : Tensor4DLoaded "V" .fp16 σ v)
    (hO : Tensor4DLoaded "O" .fp16 σ (sdpa q k v))
    (hDO : Tensor4DLoaded "dO" .fp16 σ dO)
    (hLSE : Tensor3DLoaded "lse" .fp32 σ (lseBase2 (causalLseNat q k)))
    (hDQZero : ∀ (b : Fin cfg.bwd.B) (h : Fin cfg.bwd.H) (s : Fin cfg.bwd.T) (d : Fin cfg.bwd.D),
      σ.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dQ" b.val h.val s.val d.val) =
        floatCell .fp32 (some 0)) :
    let bw := attentionBackwardReal4DCausal q k v dO (causalLseNat q k) (defaultScale cfg.bwd.D)
    ∃ σFinal es, runBwdPipeline cfg true prepSched bwdSched postSched σ = some (σFinal, es) ∧
      (∀ e ∈ es, IsFp32AtomicAdd e) ∧
      (∀ (b : Fin cfg.bwd.B) (h : Fin cfg.bwd.H) (s : Fin cfg.bwd.T) (d : Fin cfg.bwd.D),
        σFinal.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dQ_out" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dQ (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dK" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dK (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dV" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dV (b, h, s, d, ⟨⟩)))) ∧
      (∀ p : Addr, p.space = .global 0 →
        p.region ≠ ⟨"Delta"⟩ → p.region ≠ ⟨"dQ"⟩ → p.region ≠ ⟨"dK"⟩ →
        p.region ≠ ⟨"dV"⟩ → p.region ≠ ⟨"dQ_out"⟩ →
        σFinal.cell p = σ.cell p) := by
  rcases cfg with ⟨prep, bwd, post, hb1, hh1, ht1, hd1, hb2, hh2, ht2, hd2⟩
  dsimp only at *
  -- Transport O and dO to prep dims (definitionally equal once we cast Fin indices)
  let oPrep : Tensor prep.B prep.H prep.T prep.D :=
    fun (b, h, s, d, _) => sdpa q k v (b.cast hb1, h.cast hh1, s.cast ht1, d.cast hd1, ⟨⟩)
  let doPrep : Tensor prep.B prep.H prep.T prep.D :=
    fun (b, h, s, d, _) => dO (b.cast hb1, h.cast hh1, s.cast ht1, d.cast hd1, ⟨⟩)
  have hOPrep : Tensor4DLoaded "O" .fp16 σ oPrep := by
    intro b h s d
    have haddr : global4DAddr prep.H prep.T prep.D "O" b.val h.val s.val d.val =
        global4DAddr bwd.H bwd.T bwd.D "O" (b.cast hb1).val (h.cast hh1).val (s.cast ht1).val (d.cast hd1).val := by
      simp [global4DAddr, hh1, ht1, hd1]
    rw [haddr]; exact hO (b.cast hb1) (h.cast hh1) (s.cast ht1) (d.cast hd1)
  have hDOPrep : Tensor4DLoaded "dO" .fp16 σ doPrep := by
    intro b h s d
    have haddr : global4DAddr prep.H prep.T prep.D "dO" b.val h.val s.val d.val =
        global4DAddr bwd.H bwd.T bwd.D "dO" (b.cast hb1).val (h.cast hh1).val (s.cast ht1).val (d.cast hd1).val := by
      simp [global4DAddr, hh1, ht1, hd1]
    rw [haddr]; exact hDO (b.cast hb1) (h.cast hh1) (s.cast ht1) (d.cast hd1)
  obtain ⟨σ1, hrun1, hDel1, hfr1⟩ :=
    prep_grid_correct prep oPrep doPrep prepSched hPrepNd hPrepCov σ hOPrep hDOPrep
  have hIn1 : BwdInputsLoaded bwd σ1 q k v dO (causalLseNat q k) (fun (b, h, i, _) =>
      rowCorrectionMasked (fun i j => decide (j.val ≤ i.val))
        (sliceBH q b h) (sliceBH k b h) (sliceBH v b h) (sliceBH dO b h)
        (sliceBHLSE (causalLseNat q k) b h) (defaultScale bwd.D) i) := by
    refine ⟨fun b h s d => (hfr1 _ rfl (by simp [global4DAddr])).trans (hQ b h s d),
            fun b h s d => (hfr1 _ rfl (by simp [global4DAddr])).trans (hK b h s d),
            fun b h s d => (hfr1 _ rfl (by simp [global4DAddr])).trans (hV b h s d),
            fun b h s d => (hfr1 _ rfl (by simp [global4DAddr])).trans (hDO b h s d),
            fun b h s => (hfr1 _ rfl (by simp [global3DAddr])).trans (hLSE b h s), ?_⟩
    intro b h s
    have haddr : global3DAddr bwd.H bwd.T "Delta" b.val h.val s.val =
        global3DAddr prep.H prep.T "Delta" (b.cast hb1.symm).val (h.cast hh1.symm).val (s.cast ht1.symm).val := by
      simp [global3DAddr, hh1, ht1]
    rw [haddr, hDel1 (b.cast hb1.symm) (h.cast hh1.symm) (s.cast ht1.symm)]
    congr 2
    dsimp only
    rw [← dot_sdpa_dO_eq_rowCorrectionCausal q k v dO b h s]
    refine Finset.sum_nbij (fun d : Fin prep.D => d.cast hd1)
      (fun _ _ => Finset.mem_univ _)
      (fun a _ c _ h => Fin.ext (by simpa using congrArg Fin.val h))
      (fun y _ => ⟨y.cast hd1.symm, Finset.mem_univ _, Fin.ext rfl⟩)
      (fun d _ => ?_)
    simp [oPrep, doPrep]
  have hDQZero1 : ∀ (b : Fin bwd.B) (h : Fin bwd.H) (s : Fin bwd.T) (d : Fin bwd.D),
      σ1.cell (global4DAddr bwd.H bwd.T bwd.D "dQ" b.val h.val s.val d.val) = floatCell .fp32 (some 0) :=
    fun b h s d => (hfr1 _ rfl (by simp [global4DAddr])).trans (hDQZero b h s d)
  obtain ⟨σ2, es, hrun2, hfp32, hvals2, _, hfr2⟩ :=
    tilelang_causal_backward_grid_correct bwd q k v dO (causalLseNat q k) bwdSched hBwdNd hBwdCov σ1 hIn1 hDQZero1
  let bw := attentionBackwardReal4DCausal q k v dO (causalLseNat q k) (defaultScale bwd.D)
  let dqPost : Tensor post.B post.H post.T post.D :=
    fun (b, h, s, d, _) => bw.dQ (b.cast hb2, h.cast hh2, s.cast ht2, d.cast hd2, ⟨⟩)
  have hDQ2 : Tensor4DLoaded "dQ" .fp32 σ2 dqPost := by
    intro b h s d
    have haddr : global4DAddr post.H post.T post.D "dQ" b.val h.val s.val d.val =
        global4DAddr bwd.H bwd.T bwd.D "dQ" (b.cast hb2).val (h.cast hh2).val (s.cast ht2).val (d.cast hd2).val := by
      simp [global4DAddr, hh2, ht2, hd2]
    rw [haddr]; exact (hvals2 (b.cast hb2) (h.cast hh2) (s.cast ht2) (d.cast hd2)).1
  obtain ⟨σ3, hrun3, hDQOut3, hfr3⟩ :=
    post_grid_correct post dqPost postSched hPostNd hPostCov σ2 hDQ2
  refine ⟨σ3, es, ?_, hfp32, ?_, ?_⟩
  · unfold runBwdPipeline
    simp only [Option.bind_eq_bind, hrun1, hrun2, hrun3, Option.bind_some]
    rfl
  · intro b h s d
    have haddrOut : global4DAddr bwd.H bwd.T bwd.D "dQ_out" b.val h.val s.val d.val =
        global4DAddr post.H post.T post.D "dQ_out" (b.cast hb2.symm).val (h.cast hh2.symm).val
          (s.cast ht2.symm).val (d.cast hd2.symm).val := by
      simp [global4DAddr, hh2, ht2, hd2]
    refine ⟨?_, (hfr3 _ rfl (by simp [global4DAddr])).trans (hvals2 b h s d).2.1,
      (hfr3 _ rfl (by simp [global4DAddr])).trans (hvals2 b h s d).2.2⟩
    rw [haddrOut, hDQOut3 (b.cast hb2.symm) (h.cast hh2.symm) (s.cast ht2.symm) (d.cast hd2.symm)]
    simp [dqPost]; rfl
  · intro p hsp hnotDel hnotQ hnotK hnotV hnotOut
    exact (hfr3 p hsp hnotOut).trans ((hfr2 p hsp hnotQ hnotK hnotV).trans (hfr1 p hsp hnotDel))

end

#axiomsClean exp2_bwd_eq_exp
#axiomsClean dot_sdpa_dO_eq_rowCorrectionCausal
#axiomsClean dot_unmasked_dO_eq_rowCorrection
#axiomsClean atomicAdd_fp32_comm
#axiomsClean applyEmissions_perm
#axiomsClean prep_cta_correct
#axiomsClean prep_grid_correct
#axiomsClean BwdConfig.causal_bwd_loop_start_skip
#axiomsClean bwd_cta_correct_gen
#axiomsClean bwd_grid_correct_gen
#axiomsClean tilelang_causal_backward_grid_correct
#axiomsClean tilelang_noncausal_backward_grid_correct
#axiomsClean noncausal_bwd_disagrees_with_causal
#axiomsClean zero_delta_disagrees_with_causal
#axiomsClean post_grid_correct
#axiomsClean pipeline_causal_backward_correct

#print_trust_assumptions exp2_bwd_eq_exp
#print_trust_assumptions dot_sdpa_dO_eq_rowCorrectionCausal
#print_trust_assumptions applyEmissions_perm
#print_trust_assumptions prep_grid_correct
#print_trust_assumptions tilelang_causal_backward_grid_correct
#print_trust_assumptions noncausal_bwd_disagrees_with_causal
#print_trust_assumptions zero_delta_disagrees_with_causal
#print_trust_assumptions post_grid_correct
#print_trust_assumptions pipeline_causal_backward_correct

end VeriTile.Bench.NanoGPT.Attention.TileLang.Backward
