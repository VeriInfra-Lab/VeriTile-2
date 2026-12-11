import VeriTile.Dist.Spec.AllGather
import VeriTile.Triton.KernelLemmas.Matmul

/-! Contract of the fixed `allgather_group_gemm` path (K-M.11, #190), first part.

The fixed dispatcher (`allgather_group_gemm_fixed.py`, 436–486) gathers every PE's input with
`all_gather_into_tensor(..., async_op=False)` (427–433) and then launches the indexed grouped GEMM
`kernel_consumer_m_parallel_scatter_group_gemm` (532–599) on the same current stream.

This file states what one valid output lane must hold: slot `t` reads row `t / TOP_K` of the
gathered operand (the signed S7.2 `allGather`) and the weight of the expert it is routed to.
The collective's result is the named premise `Gathered`. Owner decision 2026-12-10 on
question 1, option (a): it stays a named premise here and is drafted as a registry row like
A15, which the owner signs in the D6 sign package. The registry row is §7 A20
`d6_fixed_allgather_gathered`; `consumer_launch` carries its opaque premise next to `Gathered`. -/

namespace VeriTile.Bench.MoeAGGroupGemm
open VeriTile.Triton VeriTile.Dist

/-- Geometry of one fixed launch. `w` is `ctx.num_ranks`, `rows` is `ntokens_per_rank`,
`K` is the contraction length `ctx.K`, `topk` is `TOP_K` and `bk` is `BLOCK_SIZE_K`. -/
structure Shape where
  w : Nat
  rows : Nat
  K : Nat
  topk : Nat
  bk : Nat
  posTopk : 0 < topk
  posBk : 0 < bk

namespace Shape

/-- Output slots, the kernel's `M` (fixed listing 452). -/
def M (g : Shape) : Nat := g.w * g.rows * g.topk

/-- Trip count of the K loop, `tl.cdiv(K, BLOCK_SIZE_K)` (fixed listing 586). -/
def kIters (g : Shape) : Nat := (g.K + g.bk - 1) / g.bk

/-- Row of the gathered operand that slot `t` reads: `offs_token // TOP_K` (fixed listing 577). -/
def tokenRow (g : Shape) (t : Fin g.M) : Fin (g.w * g.rows) :=
  ⟨t.val / g.topk, (Nat.div_lt_iff_lt_mul g.posTopk).mpr t.isLt⟩

end Shape

/-- The collective's result on rank `r`: the row-major gathered buffer `buf` holds the
S7.2 allgather of the input shards `x`. -/
def Gathered (g : Shape) (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w)
    (buf : Nat → Nat → ℝ) : Prop :=
  ∀ (row : Fin (g.w * g.rows)) (k : Fin g.K), buf row.val k.val = allGather x r (row, k)

/-- `BLOCK_SIZE_K` divides `K`. Owner decision 2026-12-10 on question 2, option (b1): the
fixed dispatcher now raises unless `ctx.K % ctx.BLOCK_K == 0` before the launch (fixed listing
441, checked by `check_sources.py`), so every launch it submits satisfies this premise
(`KTileDivides.of_hostCheck`). The original source checks nothing; `tail_undef_changes_output`
shows what goes wrong without it. -/
def KTileDivides (g : Shape) : Prop := g.bk ∣ g.K

/-- The fixed dispatcher's host check `if ctx.K % ctx.BLOCK_K != 0: raise …` (fixed listing
441): a launch that passes it satisfies `KTileDivides`. -/
theorem KTileDivides.of_hostCheck (g : Shape) (hpass : ¬ g.K % g.bk ≠ 0) : KTileDivides g :=
  Nat.dvd_of_mod_eq_zero (Decidable.of_not_not hpass)

/-- Named premise for owner question 3, option (a) (owner decision 2026-12-10): the routing
tables that `calc_sorted_gather_index_kernel` and `threadblock_swizzle_ag_moe_kernel` write on
the same stream before the consumer, read as the int32 values the consumer loads. Only the
consumer is proved; both routing kernels are unproved (follow-up #1446). `tiledM pm` is
`tiled_m[pm]`, `sortedIds o` is `sorted_token_ids[o]`, `expertIds pm` is `expert_ids[pm]`.
Lane `i` of tile `pm` holds slot `sortedIds (tiledM pm * BLOCK_SIZE_M + i)`. -/
structure RoutingTables (M BM ntilesPad numBlockM : Nat) (tiledM sortedIds expertIds : Nat → Int)
    (expertOf : Nat → Nat) : Prop where
  /-- Every tile has a CTA row: `ntiles_pad ≤ num_block_m`. -/
  pad_le : ntilesPad ≤ numBlockM
  /-- `tiled_m` of a running tile is a nonnegative tile index. -/
  tiled_nonneg : ∀ pm < ntilesPad, 0 ≤ tiledM pm
  /-- `expert_ids` of a running tile is a nonnegative expert index. -/
  expert_nonneg : ∀ pm < ntilesPad, 0 ≤ expertIds pm
  /-- A slot in a lane of tile `pm` is routed to the tile's expert. -/
  expert : ∀ pm < ntilesPad, ∀ i < BM, ∀ t < M,
    sortedIds ((tiledM pm).toNat * BM + i) = t → expertOf t = (expertIds pm).toNat
  /-- Every slot `t < M` sits in exactly one lane of the running tiles. Padding (`-1`) and
  every other value outside `[0, M)` is masked off by `token_mask`. -/
  cover : ∀ t < M, ∃! p : Nat × Nat, p.1 < ntilesPad ∧ p.2 < BM ∧
    sortedIds ((tiledM p.1).toNat * BM + p.2) = t

/-- Named host premise on the output layout: distinct (slot, column) pairs with column `< N`
have distinct C offsets. A contiguous `c` (`torch.empty`) has `stride_cm = N` and
`stride_cn = 1`. The host does not check the strides. -/
def COutLayout (N scm scn : Nat) : Prop := 0 < scn ∧ N * scn ≤ scm

/-- Specification of output cell `(t, n)` on rank `r`: the gathered token row of slot `t`
times column `n` of the weight of expert `expertOf t`, in S3 real arithmetic. -/
noncomputable def expected (g : Shape) (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w)
    (b : Nat → Nat → Nat → ℝ) (expertOf : Nat → Nat) (t : Fin g.M) (n : Nat) : ℝ :=
  gemmSum (fun k => if hk : k < g.K then allGather x r (g.tokenRow t, ⟨k, hk⟩) else 0)
    (fun k => b (expertOf t.val) k n) g.K

/-- One summand of the K loop at key `k` for slot `t`, expert `e` and loaded column `n`.
Both loads mask `offs_k < K - k * BLOCK_SIZE_K` and pass no `other`, so a masked-off lane
holds an undefined value: `ua k` for `A`, `ub k` for `B` (fixed listing 587–588). -/
noncomputable def laneTerm (g : Shape) (buf : Nat → Nat → ℝ) (b : Nat → Nat → Nat → ℝ)
    (e t n : Nat) (ua ub : Nat → ℝ) (k : Nat) : ℝ :=
  (if k < g.K then buf (t / g.topk) k else ua k) * (if k < g.K then b e k n else ub k)

/-- The accumulator of one valid lane (`token_mask` true) after the whole K loop:
`kIters` blocks of `bk` keys, block `kk` covering keys `kk * bk + j` (fixed listing 585–593). -/
noncomputable def laneValue (g : Shape) (buf : Nat → Nat → ℝ) (b : Nat → Nat → Nat → ℝ)
    (e t n : Nat) (ua ub : Nat → ℝ) : ℝ :=
  ∑ kk : Fin g.kIters, ∑ j : Fin g.bk, laneTerm g buf b e t n ua ub (kk.val * g.bk + j.val)

end VeriTile.Bench.MoeAGGroupGemm
