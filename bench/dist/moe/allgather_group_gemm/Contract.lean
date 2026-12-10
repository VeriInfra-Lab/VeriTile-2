import VeriTile.Dist.Spec.AllGather
import VeriTile.Triton.KernelLemmas.Matmul

/-! Contract of the fixed `allgather_group_gemm` path (K-M.11, #190), first part.

The fixed dispatcher (`allgather_group_gemm_fixed.py`, 436–486) gathers every PE's input with
`all_gather_into_tensor(..., async_op=False)` (427–433) and then launches the indexed grouped GEMM
`kernel_consumer_m_parallel_scatter_group_gemm` (532–599) on the same current stream.

This file states what one valid output lane must hold: slot `t` reads row `t / TOP_K` of the
gathered operand (the signed S7.2 `allGather`) and the weight of the expert it is routed to.
The collective's result is the named premise `Gathered`. It is not a registered trust
assumption; how the collective is to be justified is an owner question of #190. -/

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
