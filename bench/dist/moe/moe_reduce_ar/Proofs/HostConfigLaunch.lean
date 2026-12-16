import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.moe_reduce_ar.Proofs.Reference

/-! # Host Configuration & Multi-Token Geometry, Launch, and `SoundLaunch` for MoE D5 (`moe_reduce_ar`, `#1517` Part 2)

A separate parametric hand-written model sitting **beside** the 11 signed D5 rows, modelling the
host launch configuration of `run_moe_reduce_ar` (`moe_reduce_ar_fixed.py:585–693`, pinned
`D5:670–695`) under the built-in host premise that `n_chunks` divides `N` and `N // n_chunks` is a
power of two:
- The host passes `block_size_n = triton.next_power_of_2(ctx.N // n_chunks)` (pinned `D5:683–685`),
  while the kernel computes `N_per_chunk = N // N_CHUNKS` (`D5:587`). `HostGeo.N_per_chunk := BN`
  identifies the two, which matches the source only when `n_chunks` divides `N` and `N // n_chunks`
  is a power of two (`blocks_n_per_chunk = cdiv N_per_chunk BN = 1`, one N-tile per chunk with
  `tid_n = 0`). For other `N`, the host's `BLOCK_SIZE_N` exceeds the kernel's `N_per_chunk`, and
  this model does not cover that configuration.
- `BLOCK_SIZE_M ≥ 1` (including `BLOCK_SIZE_M > 1`),
- `ntokens ≥ 1` (including `ntokens > 1` and non-multiples of `BLOCK_SIZE_M`, tiled into
  `M_tiles = cdiv ntokens BLOCK_SIZE_M` with `mask_m := offs_m < ntokens` protecting tail rows
  `ntokens ≤ offs_m < M_tiles * BLOCK_SIZE_M`),
- `N_CHUNKS ≥ 1` (including `N_CHUNKS > 2`), `R ≥ 2` ranks, `K ≥ 1` expert slots (`TOPK`), and
  `P ≥ 1` consumer CTAs per rank (`NUM_COMM_SM`),
- Host strided CTA tile assignment: for each chunk `ch : Fin C`, consumer CTA `p : Fin P` owns
  M-tiles `{ mTile : Fin M_tiles | mTile % P = p }` across all `BN = N_per_chunk` columns of
  chunk `ch`. In particular, when `ntokens ≤ BM` (`M_tiles = 1`), CTA `pid = 0` owns the single
  tile per chunk while CTAs `pid > 0` execute empty tile loops yet still participate in the
  `gemm_done_flag` wait and both cooperative grid barriers.

## Honest boundaries (`no, abstract model`, unsigned)
This module defines a separate hand-written parametric `Dist.Launch` model sitting beside the 11
signed D5 rows; no theorem presents any signed D5 row as a special case of this model. The model
omits the kernel's column mask `mask_n = offs_n < N_per_chunk` (`D5:608`, `D5:635`) and fixes one
N-tile per chunk for every `tileCols?` (whereas the kernel computes
`blocks_n_per_chunk = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)` at `D5:589`); accordingly,
`mismatched_bn_breaks_partition` (a Nat-only arithmetic statement), `oversized_bn_overlaps_next_chunk`,
and `undersized_bn_not_implements_all` are negative controls of the model, which omits `mask_n` and
fixes one N-tile per chunk, not descriptions of source behavior. Non-power-of-two `N // n_chunks`
configurations (`BLOCK_SIZE_N > N_per_chunk` with `mask_n`), compiled multi-token frontend bodies,
full GEMM matmul IR (`#882`/`tl.cdiv`/`#1213`), whole-CTA E4 persistent producer, `#187`
reduce-segment reuse, FP32→BF16 rounding in the launch model (DL-65), non-cooperative fallback,
`#1274` repeated-call reuse, and physical GPU execution remain open.
-/

namespace VeriTile.Bench.MoeReduceAR.HostConfigMultiToken

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators
open private cell_write_of_visible cell_write_of_not_visible DistState.write from VeriTile.Dist.State

/-! ### Section 1: Ceiling division, `HostGeo`, and host tile-assignment partition/bijection -/

/-- Triton ceiling division `tl.cdiv(a, b) = (a + b - 1) / b`. -/
def cdiv (a b : Nat) : Nat := (a + b - 1) / b

theorem cdiv_pos {a b : Nat} (ha : 1 ≤ a) (hb : 1 ≤ b) : 1 ≤ cdiv a b := by
  unfold cdiv
  have h1 : b ≤ a + b - 1 := by omega
  have h2 := Nat.div_le_div_right (c := b) h1
  rwa [Nat.div_self (by omega : 0 < b)] at h2

theorem cdiv_self {b : Nat} (hb : 1 ≤ b) : cdiv b b = 1 := by
  unfold cdiv
  have h1 : b + b - 1 = b + (b - 1) := by omega
  rw [h1, Nat.add_div_left (b - 1) (by omega : 0 < b), Nat.div_eq_of_lt (by omega : b - 1 < b)]

theorem cdiv_eq_one_of_le {a b : Nat} (ha : 1 ≤ a) (hle : a ≤ b) : cdiv a b = 1 := by
  unfold cdiv
  have h1 : a + b - 1 = b + (a - 1) := by omega
  rw [h1, Nat.add_div_left (a - 1) (by omega : 0 < b), Nat.div_eq_of_lt (by omega : a - 1 < b)]

theorem div_lt_cdiv {t a b : Nat} (ht : t < a) (hb : 1 ≤ b) : t / b < cdiv a b := by
  unfold cdiv
  rw [Nat.lt_iff_add_one_le]
  have h1 : (t / b + 1) * b ≤ a + b - 1 := by
    have hmul : (t / b) * b ≤ t := Nat.div_mul_le_self t b
    rw [Nat.add_mul, Nat.one_mul]
    omega
  exact (Nat.le_div_iff_mul_le (by omega : 0 < b)).mpr h1

theorem le_cdiv_mul {a b : Nat} (ha : 1 ≤ a) (hb : 1 ≤ b) : a ≤ cdiv a b * b := by
  have hlt : a - 1 < a := by omega
  have hdiv : (a - 1) / b < cdiv a b := div_lt_cdiv hlt hb
  have hmul : (a - 1) / b * b + (a - 1) % b = a - 1 := Nat.div_add_mod' (a - 1) b
  have hmod : (a - 1) % b < b := Nat.mod_lt (a - 1) (by omega)
  have hle : ((a - 1) / b + 1) * b ≤ cdiv a b * b := Nat.mul_le_mul_right b hdiv
  rw [Nat.add_mul, Nat.one_mul] at hle
  omega

theorem lt_cdiv_mul_iff {a b : Nat} (ha : 1 ≤ a) (hb : 1 ≤ b) :
    a < cdiv a b * b ↔ a % b ≠ 0 := by
  constructor
  · intro hlt hmod0
    have hdiv : a = (a / b) * b := by
      have := Nat.div_add_mod' a b
      omega
    have hc : cdiv a b = a / b := by
      unfold cdiv
      have hsub : a + b - 1 = (a / b) * b + (b - 1) := by omega
      rw [hsub, Nat.mul_comm (a / b) b, Nat.mul_add_div (by omega : 0 < b),
        Nat.div_eq_of_lt (by omega : b - 1 < b), Nat.add_zero]
    rw [hc] at hlt
    omega
  · intro hne
    have hle := le_cdiv_mul ha hb
    by_contra hnot
    have heq : a = cdiv a b * b := by omega
    rw [heq, Nat.mul_mod_left] at hne
    exact hne rfl

/-- Explicit host tile-assignment predicate (`D5:683–685` pinned / `moe_reduce_ar_fixed.py:684–686`):
the host passes `block_size_n = triton.next_power_of_2(ctx.N // n_chunks)` while the kernel uses
`N_per_chunk = N // N_CHUNKS` (`D5:587`). Identifying `BN = N_per_chunk` matches the source only
when `n_chunks` divides `N` and `N // n_chunks` is a power of two; for other `N`, host
`BLOCK_SIZE_N` exceeds `N_per_chunk` and is not covered by this model. -/
def IsHostTileConfig (N_per_chunk BN : Nat) : Prop := BN = N_per_chunk

/-- Parametric host-configuration geometry for D5 `moe_reduce_ar` (`D5:670–695`):
- `R ≥ 2`: ranks (`num_ranks`),
- `C ≥ 1`: chunks (`N_CHUNKS`, including `C > 2`),
- `ntokens ≥ 1`: token rows (including `ntokens > 1` and `ntokens % BM ≠ 0`),
- `K ≥ 1`: expert slots / producer tiles per `(rank, chunk)` (`TOPK`),
- `BM ≥ 1`: `BLOCK_SIZE_M` (including `BM > 1`),
- `BN ≥ 1`: `BLOCK_SIZE_N = N_per_chunk` (including `BN > 1`),
- `P ≥ 1`: consumer CTAs per rank (`NUM_COMM_SM`).

**Host premise built into `HostGeo.N_per_chunk := BN`:** the host passes
`block_size_n = triton.next_power_of_2(ctx.N // n_chunks)` (`D5:683–685`) while the kernel uses
`N_per_chunk = N // N_CHUNKS` (`D5:587`). Identifying the two matches the source only when
`n_chunks` divides `N` and `N // n_chunks` is a power of two; configurations where `BLOCK_SIZE_N`
exceeds `N_per_chunk` are not covered by this model. -/
structure HostGeo where
  R : Nat
  C : Nat
  ntokens : Nat
  K : Nat
  BM : Nat
  BN : Nat
  P : Nat
  hR : 2 ≤ R
  hC : 1 ≤ C
  hTok : 1 ≤ ntokens
  hK : 1 ≤ K
  hBM : 1 ≤ BM
  hBN : 1 ≤ BN
  hP : 1 ≤ P

/-- Columns per chunk `N_per_chunk := BLOCK_SIZE_N` (`D5:683–685` pinned / `D5:587` kernel),
matching the source only when `n_chunks` divides `N` and `N // n_chunks` is a power of two. -/
def HostGeo.N_per_chunk (g : HostGeo) : Nat := g.BN

/-- Total hidden dimension `N = N_CHUNKS * N_per_chunk`. -/
def HostGeo.N (g : HostGeo) : Nat := g.C * g.N_per_chunk

/-- Number of M-tiles `blocks_m = cdiv ntokens BLOCK_SIZE_M` (`D5:590`). -/
def HostGeo.M_tiles (g : HostGeo) : Nat := cdiv g.ntokens g.BM

/-- Number of N-tiles per chunk `blocks_n_per_chunk = cdiv N_per_chunk BLOCK_SIZE_N` (`D5:589`). -/
def HostGeo.blocks_n_per_chunk (g : HostGeo) : Nat := cdiv g.N_per_chunk g.BN

theorem HostGeo.N_pos (g : HostGeo) : 0 < g.N := Nat.mul_pos g.hC g.hBN

theorem HostGeo.isHostTileConfig (g : HostGeo) : IsHostTileConfig g.N_per_chunk g.BN := rfl

theorem HostGeo.blocks_n_eq_one (g : HostGeo) : g.blocks_n_per_chunk = 1 :=
  cdiv_self g.hBN

theorem HostGeo.M_tiles_pos (g : HostGeo) : 1 ≤ g.M_tiles :=
  cdiv_pos g.hTok g.hBM

theorem HostGeo.ntokens_le_padded (g : HostGeo) : g.ntokens ≤ g.M_tiles * g.BM :=
  le_cdiv_mul g.hTok g.hBM

theorem HostGeo.has_tail_row_iff (g : HostGeo) :
    g.ntokens < g.M_tiles * g.BM ↔ g.ntokens % g.BM ≠ 0 :=
  lt_cdiv_mul_iff g.hTok g.hBM

/-- Last padded row index `M_tiles * BM - 1`, which is strictly out-of-bounds (`≥ ntokens`)
whenever `ntokens % BM ≠ 0`. -/
def HostGeo.tailRow (g : HostGeo) : Nat := g.M_tiles * g.BM - 1

theorem HostGeo.tailRow_ge_ntokens (g : HostGeo) (hrem : g.ntokens % g.BM ≠ 0) :
    g.ntokens ≤ g.tailRow := by
  have hlt := (g.has_tail_row_iff).mpr hrem
  unfold HostGeo.tailRow; omega

theorem HostGeo.tailRow_lt_padded (g : HostGeo) : g.tailRow < g.M_tiles * g.BM := by
  have hpos : 0 < g.M_tiles * g.BM := Nat.mul_pos g.M_tiles_pos g.hBM
  unfold HostGeo.tailRow; omega

/-- Consumer CTA owning M-tile `mTile` in the strided host loop `range(pid, blocks_m * 1, npid)`. -/
def ownerCTA (g : HostGeo) (mTile : Fin g.M_tiles) : Fin g.P :=
  ⟨mTile.val % g.P, Nat.mod_lt _ g.hP⟩

/-- Consumer CTA owning valid token row `t : Fin g.ntokens` (`mTile = t / BM`, `owner = mTile % P`). -/
def ownerCTAOfTok (g : HostGeo) (t : Fin g.ntokens) : Fin g.P :=
  ⟨(t.val / g.BM) % g.P, Nat.mod_lt _ g.hP⟩

/-- Valid tiled coordinates `(chunk, mTile, localRow, localCol)` passing the `mask_m` guard
`mTile * BM + localRow < ntokens` (with `tid_n = 0` fixed by `blocks_n_per_chunk = 1`). -/
abbrev ValidTileCoord (g : HostGeo) :=
  { x : Fin g.C × Fin g.M_tiles × Fin g.BM × Fin g.BN //
      x.2.1.val * g.BM + x.2.2.1.val < g.ntokens }

/-- Decode any valid `(tok, col) ∈ Fin ntokens × Fin N` into its unique host tile coordinate. -/
def hostTileDecode (g : HostGeo) (tc : Fin g.ntokens × Fin g.N) : ValidTileCoord g :=
  ⟨(⟨tc.2.val / g.BN, (Nat.div_lt_iff_lt_mul g.hBN).mpr tc.2.isLt⟩,
    ⟨tc.1.val / g.BM, div_lt_cdiv tc.1.isLt g.hBM⟩,
    ⟨tc.1.val % g.BM, Nat.mod_lt _ g.hBM⟩,
    ⟨tc.2.val % g.BN, Nat.mod_lt _ g.hBN⟩),
   by
     have hdm := Nat.div_add_mod' tc.1.val g.BM
     dsimp only
     omega⟩

/-- Encode any valid host tile coordinate `(ch, mTile, localRow, localCol)` back to `(tok, col)`. -/
def hostTileEncode (g : HostGeo) (x : ValidTileCoord g) : Fin g.ntokens × Fin g.N :=
  (⟨x.val.2.1.val * g.BM + x.val.2.2.1.val, x.property⟩,
   ⟨x.val.1.val * g.BN + x.val.2.2.2.val, by
     change x.val.1.val * g.BN + x.val.2.2.2.val < g.C * g.BN
     have h1 : (x.val.1.val + 1) * g.BN ≤ g.C * g.BN := Nat.mul_le_mul_right g.BN x.val.1.isLt
     rw [Nat.add_mul, Nat.one_mul] at h1
     omega⟩)

/-- **Headline tile-assignment bijection & partition theorem (`#1517` Part 2):**
Under `BLOCK_SIZE_N = N_per_chunk`, `blocks_n_per_chunk = 1` (single N-tile `tid_n = 0` per chunk),
`hostTileDecode` and `hostTileEncode` form an exact bijection between `Fin ntokens × Fin N` and
valid masked tile coordinates `(chunk, mTile, localRow, localCol)`, distinct consumer CTAs own
disjoint token rows, and every masked tail coordinate `mTile * BM + localRow ≥ ntokens` is
disjoint from all valid token rows. -/
theorem hostTileAssignment_bijection (g : HostGeo) :
    g.blocks_n_per_chunk = 1 ∧
    (∀ tc : Fin g.ntokens × Fin g.N, hostTileEncode g (hostTileDecode g tc) = tc) ∧
    (∀ x : ValidTileCoord g, hostTileDecode g (hostTileEncode g x) = x) ∧
    (∀ (t₁ t₂ : Fin g.ntokens) (p₁ p₂ : Fin g.P),
      ownerCTAOfTok g t₁ = p₁ → ownerCTAOfTok g t₂ = p₂ → p₁ ≠ p₂ → t₁ ≠ t₂) ∧
    (∀ (mTile : Fin g.M_tiles) (lr : Fin g.BM),
      g.ntokens ≤ mTile.val * g.BM + lr.val →
      ∀ tc : Fin g.ntokens × Fin g.N, tc.1.val ≠ mTile.val * g.BM + lr.val) := by
  refine ⟨g.blocks_n_eq_one, ?_, ?_, ?_, ?_⟩
  · intro ⟨t, col⟩
    apply Prod.ext
    · apply Fin.ext; exact Nat.div_add_mod' t.val g.BM
    · apply Fin.ext; exact Nat.div_add_mod' col.val g.BN
  · intro ⟨⟨ch, mTile, lr, lc⟩, hlt⟩
    apply Subtype.ext
    apply Prod.ext
    · apply Fin.ext
      dsimp only [hostTileDecode, hostTileEncode]
      rw [Nat.mul_comm ch.val g.BN, Nat.mul_add_div g.hBN,
        Nat.div_eq_of_lt lc.isLt, Nat.add_zero]
    · apply Prod.ext
      · apply Fin.ext
        dsimp only [hostTileDecode, hostTileEncode]
        rw [Nat.mul_comm mTile.val g.BM, Nat.mul_add_div g.hBM,
          Nat.div_eq_of_lt lr.isLt, Nat.add_zero]
      · apply Prod.ext
        · apply Fin.ext
          dsimp only [hostTileDecode, hostTileEncode]
          rw [Nat.mul_comm mTile.val g.BM, Nat.mul_add_mod, Nat.mod_eq_of_lt lr.isLt]
        · apply Fin.ext
          dsimp only [hostTileDecode, hostTileEncode]
          rw [Nat.mul_comm ch.val g.BN, Nat.mul_add_mod, Nat.mod_eq_of_lt lc.isLt]
  · intro t₁ t₂ p₁ p₂ h1 h2 hne heq
    subst heq; exact hne (h1.symm.trans h2)
  · intro mTile lr hge tc heq
    have := tc.1.isLt; omega

/-- **Host single-M-tile `pid = 0` specialization (`D5:683–685`):**
Whenever `ntokens ≤ BLOCK_SIZE_M`, `M_tiles = 1`, every valid token in every chunk is owned by
CTA `pid = 0`, and every CTA `pid ≠ 0` owns zero tiles per chunk. -/
theorem hostTileAssignment_singleMTile_pid0 (g : HostGeo) (hle : g.ntokens ≤ g.BM) :
    g.M_tiles = 1 ∧
    (∀ t : Fin g.ntokens, ownerCTAOfTok g t = ⟨0, g.hP⟩) ∧
    (∀ p : Fin g.P, p.val ≠ 0 → ∀ mTile : Fin g.M_tiles, ownerCTA g mTile ≠ p) := by
  have hM : g.M_tiles = 1 := cdiv_eq_one_of_le g.hTok hle
  refine ⟨hM, ?_, ?_⟩
  · intro t
    apply Fin.ext
    have hdiv : t.val / g.BM = 0 := Nat.div_eq_of_lt (Nat.lt_of_lt_of_le t.isLt hle)
    simp [ownerCTAOfTok, hdiv]
  · intro p hp mTile heq
    have hm0 : mTile.val = 0 := by omega
    have hval := congrArg Fin.val heq
    simp [ownerCTA, hm0] at hval
    exact hp hval.symm

/-- **Natural-number negative control of the model (`BLOCK_SIZE_N ≠ N_per_chunk`):**
A statement about natural numbers only (not mentioning `hostConfigLaunch`) serving as a negative
control of the model, which omits `mask_n` (`D5:608`, `D5:635`) and fixes one N-tile per chunk
(whereas the source masks columns with `mask_n` and computes
`blocks_n_per_chunk = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)` at `D5:589`). Under that fixed single-tile
unmasked arithmetic, `BN < N_per_chunk` leaves column `BN` uncovered and `BN > N_per_chunk` collides
with chunk `1` at `N_per_chunk`. -/
theorem mismatched_bn_breaks_partition (C N_per_chunk BN : Nat)
    (hC : 2 ≤ C) (hNpc : 1 ≤ N_per_chunk) (hBN : 1 ≤ BN) (hne : BN ≠ N_per_chunk) :
    (BN < N_per_chunk ∧ ∃ lc < N_per_chunk, ∀ lc' < BN, lc' ≠ lc) ∨
    (N_per_chunk < BN ∧ ∃ lc₀ < BN, ∃ lc₁ < BN,
      0 * N_per_chunk + lc₀ = 1 * N_per_chunk + lc₁ ∧
      0 * N_per_chunk + lc₀ < C * N_per_chunk) := by
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · exact Or.inl ⟨hlt, BN, hlt, fun lc' hlc' => by omega⟩
  · refine Or.inr ⟨hgt, N_per_chunk, hgt, 0, hBN, by omega, ?_⟩
    have h2 : 2 * N_per_chunk ≤ C * N_per_chunk := Nat.mul_le_mul_right N_per_chunk hC
    omega

/-! ### Section 2: Post-GEMM inputs, addresses, tail-row framing, and S7.3 reference bridge -/

/-- Post-GEMM real input tensor: `inp r t k ch lc` is rank `r`, token `t`, expert slot `k`,
chunk `ch`, chunk-local column `lc` (global column `ch * g.BN + lc`). -/
abbrev Inputs (g : HostGeo) := Fin g.R → Fin g.ntokens → Fin g.K → Fin g.C → Fin g.BN → ℝ

/-- Linear column index `ch * g.BN + lc < g.N`. -/
def HostGeo.colIdx (g : HostGeo) (ch : Fin g.C) (lc : Fin g.BN) : Fin g.N :=
  ⟨ch.val * g.BN + lc.val, by
    change ch.val * g.BN + lc.val < g.C * g.BN
    have h1 : (ch.val + 1) * g.BN ≤ g.C * g.BN := Nat.mul_le_mul_right g.BN ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega⟩

/-- Linear `grouped_gemm_out` offset `(t * K + k) * N + (ch * BN + lc)`. -/
def gemmOff (g : HostGeo) (t k ch lc : Nat) : Nat :=
  (t * g.K + k) * g.N + (ch * g.BN + lc)

/-- Linear `symm_reduce_buffer` / `symm_output_buffer` offset `t * N + (ch * BN + lc)`. -/
def tokColOff (g : HostGeo) (t ch lc : Nat) : Nat :=
  t * g.N + (ch * g.BN + lc)

/-- Producer GEMM output cell `grouped_gemm_out[(t * K + k) * N + (ch * BN + lc)]` on rank `r`. -/
def gemmCell (g : HostGeo) (r t k ch lc : Nat) : Addr :=
  ⟨.global r, "grouped_gemm_out", gemmOff g t k ch lc⟩

/-- Producer arrival counter cell `gemm_counter[ch]` on rank `r`. -/
def cntCell (r ch : Nat) : Addr := ⟨.global r, "gemm_counter", ch⟩

/-- Producer-to-consumer chunk ready flag `gemm_done_flag[ch]` on rank `r`. -/
def gemmDoneCell (r ch : Nat) : Addr := ⟨.global r, "gemm_done_flag", ch⟩

/-- Symmetric local top-k reduced buffer cell `symm_reduce_buffer[t * N + (ch * BN + lc)]` on rank `r`. -/
def reduceCell (g : HostGeo) (r t ch lc : Nat) : Addr :=
  ⟨.global r, "symm_reduce_buffer", tokColOff g t ch lc⟩

/-- Symmetric cross-PE ready flag `topk_done_ptr[ch]` on rank `r`. -/
def topkDoneCell (r ch : Nat) : Addr := ⟨.global r, "topk_done_ptr", ch⟩

/-- Symmetric final allreduce output cell `symm_output_buffer[t * N + (ch * BN + lc)]` on rank `r`. -/
def outCell (g : HostGeo) (r t ch lc : Nat) : Addr :=
  ⟨.global r, "symm_output_buffer", tokColOff g t ch lc⟩

/-- Symmetric regions matching `MoEReduceARContext.__post_init__` (`D5:297–304`). -/
def isSymm : RegionName → Bool
  | "symm_reduce_buffer" | "topk_done_ptr" | "symm_output_buffer" => true
  | _ => false

/-- Consumer CTA `p` on rank `r` (1-D coordinate `[p.val]`). -/
def cons (g : HostGeo) (r : Fin g.R) (p : Fin g.P) : Agent :=
  .cta ⟨r.val, [p.val]⟩

/-- Producer CTA `(ch, k)` on rank `r` (1-D coordinate `[g.P + ch.val * g.K + k.val]`). -/
def prod (g : HostGeo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) : Agent :=
  .cta ⟨r.val, [g.P + ch.val * g.K + k.val]⟩

/-- Single per-rank cooperative grid barrier counter for `barrier_on_this_grid` on rank `r`. -/
def gridBar {g : HostGeo} (r : Fin g.R) : Counter := .rendezvous r.val

/-- Canonical zero/one indices. -/
def rZero (g : HostGeo) : Fin g.R := ⟨0, by have := g.hR; omega⟩
def rOne (g : HostGeo) : Fin g.R := ⟨1, by have := g.hR; omega⟩
def chZero (g : HostGeo) : Fin g.C := ⟨0, g.hC⟩
def tZero (g : HostGeo) : Fin g.ntokens := ⟨0, g.hTok⟩
def kZero (g : HostGeo) : Fin g.K := ⟨0, g.hK⟩
def pZero (g : HostGeo) : Fin g.P := ⟨0, g.hP⟩
def lcZero (g : HostGeo) : Fin g.BN := ⟨0, g.hBN⟩

/-! #### Address and actor injectivity lemmas -/

theorem col_lt_N (g : HostGeo) (ch : Fin g.C) (lc : Fin g.BN) : ch.val * g.BN + lc.val < g.N :=
  (g.colIdx ch lc).isLt

private theorem mixed_radix_inj {B a₁ b₁ a₂ b₂ : Nat} (hb₁ : b₁ < B) (hb₂ : b₂ < B)
    (heq : a₁ * B + b₁ = a₂ * B + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have hpos : 0 < B := by omega
  have hdiv : (a₁ * B + b₁) / B = (a₂ * B + b₂) / B := congrArg (· / B) heq
  rw [Nat.mul_comm a₁ B, Nat.mul_add_div hpos, Nat.div_eq_of_lt hb₁, Nat.add_zero,
      Nat.mul_comm a₂ B, Nat.mul_add_div hpos, Nat.div_eq_of_lt hb₂, Nat.add_zero] at hdiv
  exact ⟨hdiv, by rw [hdiv] at heq; omega⟩

theorem tokColOff_inj {g : HostGeo} {t₁ t₂ : Nat} {ch₁ ch₂ : Fin g.C} {lc₁ lc₂ : Fin g.BN}
    (h : tokColOff g t₁ ch₁.val lc₁.val = tokColOff g t₂ ch₂.val lc₂.val) :
    t₁ = t₂ ∧ ch₁ = ch₂ ∧ lc₁ = lc₂ := by
  obtain ⟨ht, hcol⟩ := mixed_radix_inj (col_lt_N g ch₁ lc₁) (col_lt_N g ch₂ lc₂) h
  obtain ⟨hch, hlc⟩ := mixed_radix_inj lc₁.isLt lc₂.isLt hcol
  exact ⟨ht, Fin.ext hch, Fin.ext hlc⟩

theorem gemmOff_inj {g : HostGeo} {t₁ t₂ : Fin g.ntokens} {k₁ k₂ : Fin g.K}
    {ch₁ ch₂ : Fin g.C} {lc₁ lc₂ : Fin g.BN}
    (h : gemmOff g t₁.val k₁.val ch₁.val lc₁.val = gemmOff g t₂.val k₂.val ch₂.val lc₂.val) :
    t₁ = t₂ ∧ k₁ = k₂ ∧ ch₁ = ch₂ ∧ lc₁ = lc₂ := by
  obtain ⟨htk, hcol⟩ := mixed_radix_inj (col_lt_N g ch₁ lc₁) (col_lt_N g ch₂ lc₂) h
  obtain ⟨ht, hk⟩ := mixed_radix_inj k₁.isLt k₂.isLt htk
  obtain ⟨hch, hlc⟩ := mixed_radix_inj lc₁.isLt lc₂.isLt hcol
  exact ⟨Fin.ext ht, Fin.ext hk, Fin.ext hch, Fin.ext hlc⟩

theorem cons_inj {g : HostGeo} {r₁ r₂ : Fin g.R} {p₁ p₂ : Fin g.P}
    (h : cons g r₁ p₁ = cons g r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [cons, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem prod_inj {g : HostGeo} {r₁ r₂ : Fin g.R} {ch₁ ch₂ : Fin g.C} {k₁ k₂ : Fin g.K}
    (h : prod g r₁ ch₁ k₁ = prod g r₂ ch₂ k₂) : r₁ = r₂ ∧ ch₁ = ch₂ ∧ k₁ = k₂ := by
  simp only [prod, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  have hrem : ch₁.val * g.K + k₁.val = ch₂.val * g.K + k₂.val := by omega
  obtain ⟨hch, hk⟩ := mixed_radix_inj k₁.isLt k₂.isLt hrem
  exact ⟨Fin.ext h.1, Fin.ext hch, Fin.ext hk⟩

theorem prod_ne_cons {g : HostGeo} (r₁ : Fin g.R) (ch : Fin g.C) (k : Fin g.K)
    (r₂ : Fin g.R) (p : Fin g.P) : prod g r₁ ch k ≠ cons g r₂ p := by
  intro h
  simp only [prod, cons, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  have := p.isLt; omega

theorem gridBar_inj {g : HostGeo} {r₁ r₂ : Fin g.R} (h : gridBar r₁ = gridBar r₂) : r₁ = r₂ := by
  exact Fin.ext (Counter.rendezvous.inj h)

/-- Set of addresses written by `repHostConfigLaunch g` (strictly valid token rows `t < ntokens`
and flag/counter slots; masked tail rows `tok ≥ ntokens` are excluded). -/
inductive WrittenByHostConfig (g : HostGeo) : Addr → Prop where
  | gemm (r : Fin g.R) (t : Fin g.ntokens) (k : Fin g.K) (ch : Fin g.C) (lc : Fin g.BN) :
      WrittenByHostConfig g (gemmCell g r.val t.val k.val ch.val lc.val)
  | cnt (r : Fin g.R) (ch : Fin g.C) :
      WrittenByHostConfig g (cntCell r.val ch.val)
  | gemmDone (r : Fin g.R) (ch : Fin g.C) :
      WrittenByHostConfig g (gemmDoneCell r.val ch.val)
  | reduce (r : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN) :
      WrittenByHostConfig g (reduceCell g r.val t.val ch.val lc.val)
  | topkDone (r : Fin g.R) (ch : Fin g.C) :
      WrittenByHostConfig g (topkDoneCell r.val ch.val)
  | out (r : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN) :
      WrittenByHostConfig g (outCell g r.val t.val ch.val lc.val)

/-- Any out-of-bounds tail row `tok ≥ g.ntokens` (including `g.tailRow` when `ntokens % BM ≠ 0`)
is outside `WrittenByHostConfig g` for both `symm_reduce_buffer` and `symm_output_buffer`. -/
theorem tailRow_not_written (g : HostGeo) (r tok : Nat) (ch : Fin g.C) (lc : Fin g.BN)
    (hge : g.ntokens ≤ tok) :
    ¬ WrittenByHostConfig g (reduceCell g r tok ch.val lc.val) ∧
    ¬ WrittenByHostConfig g (outCell g r tok ch.val lc.val) := by
  constructor
  · intro hw
    generalize hq : reduceCell g r tok ch.val lc.val = q at hw
    cases hw with
    | reduce r' t' ch' lc' =>
      simp only [reduceCell, Addr.mk.injEq, Space.global.injEq] at hq
      obtain ⟨ht, _, _⟩ := tokColOff_inj hq.2.2
      have := t'.isLt; omega
    | gemm _ _ _ _ _ | cnt _ _ | gemmDone _ _ | topkDone _ _ | out _ _ _ _ =>
      simp [reduceCell, gemmCell, cntCell, gemmDoneCell, topkDoneCell, outCell] at hq
  · intro hw
    generalize hq : outCell g r tok ch.val lc.val = q at hw
    cases hw with
    | out r' t' ch' lc' =>
      simp only [outCell, Addr.mk.injEq, Space.global.injEq] at hq
      obtain ⟨ht, _, _⟩ := tokColOff_inj hq.2.2
      have := t'.isLt; omega
    | gemm _ _ _ _ _ | cnt _ _ | gemmDone _ _ | reduce _ _ _ _ | topkDone _ _ =>
      simp [outCell, gemmCell, cntCell, gemmDoneCell, reduceCell, topkDoneCell] at hq

/-! #### S7.3 `Reference.output` bridge -/

/-- Canonical covering reduction order over `Fin g.R`. -/
def canonOrder (g : HostGeo) : Fin g.R → Fin g.ntokens × Fin g.N → ReduceOrder (Fin g.R) :=
  fun _ _ => ReduceOrder.ofList (List.finRange g.R)

theorem canonOrder_covers (g : HostGeo) (dst : Fin g.R) (tc : Fin g.ntokens × Fin g.N) :
    (canonOrder g dst tc).Covers :=
  ReduceOrder.ofList_coversOn (List.nodup_finRange g.R) (by simp)

/-- Split linear column `col : Fin g.N` back into `(ch : Fin g.C, lc : Fin g.BN)`. -/
def HostGeo.splitCol (g : HostGeo) (col : Fin g.N) : Fin g.C × Fin g.BN :=
  (⟨col.val / g.BN, (Nat.div_lt_iff_lt_mul g.hBN).mpr col.isLt⟩,
   ⟨col.val % g.BN, Nat.mod_lt col.val g.hBN⟩)

theorem HostGeo.splitCol_colIdx (g : HostGeo) (ch : Fin g.C) (lc : Fin g.BN) :
    g.splitCol (g.colIdx ch lc) = (ch, lc) := by
  apply Prod.ext
  · apply Fin.ext
    simp only [HostGeo.splitCol, HostGeo.colIdx]
    rw [Nat.mul_comm ch.val g.BN, Nat.mul_add_div g.hBN,
      Nat.div_eq_of_lt lc.isLt, Nat.add_zero]
  · apply Fin.ext
    simp only [HostGeo.splitCol, HostGeo.colIdx]
    rw [Nat.mul_comm ch.val g.BN, Nat.mul_add_mod, Nat.mod_eq_of_lt lc.isLt]

/-- Lift `Inputs g` to the 4-argument shape of signed S7.3 `Reference.output`. -/
def toRefRows (g : HostGeo) (inp : Inputs g) :
    Fin g.R → Fin g.ntokens → Fin g.K → Fin g.N → ℝ :=
  fun r t k col =>
    let cl := g.splitCol col
    inp r t k cl.1 cl.2

/-- Exact expected S7.3 allreduce output at `(dst, t, ch, lc)`. -/
noncomputable def expectedOutput (g : HostGeo) (inp : Inputs g)
    (dst : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN) : ℝ :=
  Reference.output (canonOrder g) (toRefRows g inp) dst (t, g.colIdx ch lc)

theorem expectedOutput_eq (g : HostGeo) (inp : Inputs g)
    (dst : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN) :
    expectedOutput g inp dst t ch lc = ∑ peer : Fin g.R, ∑ k : Fin g.K, inp peer t k ch lc := by
  unfold expectedOutput
  rw [Reference.output_of_covers _ _ _ _ _ (canonOrder_covers g dst (t, g.colIdx ch lc))]
  simp [toRefRows, HostGeo.splitCol_colIdx]

/-! ### Section 3: Configuration, local-view segments, `FootprintSound`, and `Dist.Launch` -/

/-- Configuration toggles for `hostConfigLaunch`, allowing exact must-fail negative controls
on the exact same launch definition:
- `maskTailRows := false`: drops `mask_m = offs_m < ntokens`, causing tail-row OOB overwrites;
- `withProdPublish := false`: drops producer `gemm_done_flag` release;
- `withPreBarrier := false`: drops pre-publish `barrier_on_this_grid`;
- `withPostBarrier := false`: drops post-poll `barrier_on_this_grid`;
- `tileCols? := some bn'`: overrides `BLOCK_SIZE_N` away from `N_per_chunk` (`bn' < BN` leaves
  uncovered columns; `bn' > BN` overlaps into the adjacent chunk). -/
structure LaunchCfg where
  repairCounter : Bool := true
  withProdPublish : Bool := true
  withPreBarrier : Bool := true
  withPostBarrier : Bool := true
  maskTailRows : Bool := true
  tileCols? : Option Nat := none
  deriving DecidableEq

/-- Repaired host configuration (`BLOCK_SIZE_N = N_per_chunk`, masked tail rows, both barriers,
repaired `acq_rel` counter, producer publish enabled). -/
def repCfg : LaunchCfg := {}

/-- Effective N-tile width in columns (equals `g.BN = g.N_per_chunk` under `repCfg`). -/
def effTileCols (g : HostGeo) (cfg : LaunchCfg) : Nat :=
  match cfg.tileCols? with
  | none => g.BN
  | some bn => bn

/-- Row-ownership predicate for consumer CTA `p : Fin g.P` under `cfg`:
`row` falls in an M-tile owned by `p` (`(row / BM) % P = p`), lies within the padded tile grid
`row < M_tiles * BM`, and satisfies `row < ntokens` whenever `cfg.maskTailRows = true`. -/
def rowOwnedByCTA (g : HostGeo) (cfg : LaunchCfg) (p : Fin g.P) (row : Nat) : Prop :=
  row < g.M_tiles * g.BM ∧ (row / g.BM) % g.P = p.val ∧ (cfg.maskTailRows = true → row < g.ntokens)

/-- Decidable Boolean form of `rowOwnedByCTA`. -/
def rowOwnedByCTABool (g : HostGeo) (cfg : LaunchCfg) (p : Fin g.P) (row : Nat) : Bool :=
  decide (row < g.M_tiles * g.BM) && decide ((row / g.BM) % g.P = p.val) &&
    (!cfg.maskTailRows || decide (row < g.ntokens))

theorem rowOwnedByCTABool_eq_true_iff (g : HostGeo) (cfg : LaunchCfg) (p : Fin g.P) (row : Nat) :
    rowOwnedByCTABool g cfg p row = true ↔ rowOwnedByCTA g cfg p row := by
  unfold rowOwnedByCTABool rowOwnedByCTA
  cases cfg.maskTailRows <;> simp [and_assoc]

theorem rowOwnedByCTA_rep_iff (g : HostGeo) (p : Fin g.P) (row : Nat) :
    rowOwnedByCTA g repCfg p row ↔
      ∃ t : Fin g.ntokens, row = t.val ∧ ownerCTAOfTok g t = p := by
  unfold rowOwnedByCTA repCfg
  dsimp only
  constructor
  · rintro ⟨_, hmod, hlt⟩
    have ht := hlt rfl
    exact ⟨⟨row, ht⟩, rfl, Fin.ext hmod⟩
  · rintro ⟨t, rfl, hown⟩
    refine ⟨Nat.lt_of_lt_of_le t.isLt g.ntokens_le_padded, congrArg Fin.val hown, fun _ => t.isLt⟩

/-- Active column predicate for chunk `ch` under `cfg`: `ch * BN ≤ col < ch * BN + effTileCols`
within `[0, N)`. -/
def colActiveInChunk (g : HostGeo) (cfg : LaunchCfg) (ch : Fin g.C) (col : Nat) : Prop :=
  col < g.N ∧ ch.val * g.BN ≤ col ∧ col < ch.val * g.BN + effTileCols g cfg

/-- Decidable Boolean form of `colActiveInChunk`. -/
def colActiveInChunkBool (g : HostGeo) (cfg : LaunchCfg) (ch : Fin g.C) (col : Nat) : Bool :=
  decide (col < g.N) && decide (ch.val * g.BN ≤ col) &&
    decide (col < ch.val * g.BN + effTileCols g cfg)

theorem colActiveInChunkBool_eq_true_iff (g : HostGeo) (cfg : LaunchCfg) (ch : Fin g.C) (col : Nat) :
    colActiveInChunkBool g cfg ch col = true ↔ colActiveInChunk g cfg ch col := by
  unfold colActiveInChunkBool colActiveInChunk
  simp [and_assoc]

theorem colActiveInChunk_rep_iff (g : HostGeo) (ch : Fin g.C) (col : Nat) :
    colActiveInChunk g repCfg ch col ↔ ∃ lc : Fin g.BN, col = ch.val * g.BN + lc.val := by
  unfold colActiveInChunk effTileCols repCfg
  dsimp only
  constructor
  · rintro ⟨_, hge, hlt⟩
    exact ⟨⟨col - ch.val * g.BN, by omega⟩, by dsimp; omega⟩
  · rintro ⟨lc, rfl⟩
    exact ⟨col_lt_N g ch lc, by omega, by omega⟩

/-! #### Local-view map writes & `FootprintSound` segments -/

/-- Update a map of offsets inside region `reg` of CTA `a`'s local view via one `DistState.setView`. -/
noncomputable def writeLocalMap (σ : DistState) (a : Agent) (reg : RegionName)
    (val? : Nat → Option MemCell) : DistState :=
  σ.setView a { σ.view a with
    mem := fun r' o' =>
      if r' = reg then
        match val? o' with
        | some v => v
        | none => (σ.view a).mem r' o'
      else (σ.view a).mem r' o' }

private theorem writeLocalMap_cell (σ : DistState) (c : Cta) (reg : RegionName)
    (val? : Nat → Option MemCell)
    (hplain : ∀ o, ViewName.address (.cta c) reg o = ⟨.global c.rank, reg, o⟩) (q : Addr) :
    (writeLocalMap σ (.cta c) reg val?).cell q =
      if q.space = .global c.rank ∧ q.region = reg then
        match val? q.offset with
        | some v => v
        | none => σ.cell q
      else σ.cell q := by
  unfold writeLocalMap
  rw [DistState.setView_eq_setSubView]
  change (DistState.write σ (.cta c) _).cell q = _
  have hvis0 : ∀ o, ViewName.Visible (.cta c) ⟨.global c.rank, reg, o⟩ := fun o => by
    have hv := ViewName.visible_address (.cta c) reg o
    rw [hplain o] at hv
    exact hv
  by_cases hvis : ViewName.Visible (.cta c) q
  · rw [cell_write_of_visible σ (.cta c) _ q hvis]
    dsimp only
    have hiff : ViewName.name (.cta c) q hvis = reg ↔ q.space = .global c.rank ∧ q.region = reg := by
      constructor
      · intro hn
        have h1 := ViewName.address_name (.cta c) q hvis
        rw [hn, hplain q.offset] at h1
        rw [← h1]
        exact ⟨rfl, rfl⟩
      · rintro ⟨hs, hr⟩
        have hq : q = ⟨.global c.rank, reg, q.offset⟩ := by cases q; cases hs; cases hr; rfl
        have hna := ViewName.name_address (.cta c) reg q.offset (by rw [hplain]; exact hvis0 q.offset)
        have hq' : ViewName.address (.cta c) reg q.offset = q := (hplain q.offset).trans hq.symm
        revert hvis; rw [← hq']; intro _; exact hna
    by_cases hcond : q.space = .global c.rank ∧ q.region = reg
    · rw [if_pos (hiff.mpr hcond), if_pos hcond]
      cases val? q.offset with
      | some v => rfl
      | none =>
        have hv : (σ.view (.cta c)).mem (ViewName.name (.cta c) q hvis) q.offset =
            σ.cell (ViewName.address (.cta c) (ViewName.name (.cta c) q hvis) q.offset) := rfl
        rw [hv, ViewName.address_name]
    · rw [if_neg (mt hiff.mp hcond), if_neg hcond]
      have hv : (σ.view (.cta c)).mem (ViewName.name (.cta c) q hvis) q.offset =
          σ.cell (ViewName.address (.cta c) (ViewName.name (.cta c) q hvis) q.offset) := rfl
      rw [hv, ViewName.address_name]
  · rw [cell_write_of_not_visible σ (.cta c) _ q hvis]
    have hnot : ¬ (q.space = .global c.rank ∧ q.region = reg) := by
      rintro ⟨hs, hr⟩
      apply hvis
      cases q; cases hs; cases hr
      exact hvis0 _
    rw [if_neg hnot]

private theorem sameLocal_setView_self (σ : DistState) (c : Cta) (mem' : RegionName → Nat → MemCell) :
    DistState.SameLocal (.cta c) σ (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }) := by
  unfold DistState.SameLocal
  have hview : (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }).view (.cta c) =
      { σ.view (.cta c) with mem := mem' } :=
    DistState.view_setView rfl σ _ rfl rfl rfl
  rw [hview]

private theorem sameLocal_setView_other (σ : DistState) (c : Cta) (b : Agent)
    (mem' : RegionName → Nat → MemCell) (h1 : ¬ b.within (.cta c)) :
    DistState.SameLocal b σ (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }) :=
  DistState.sameLocal_setView_ne σ (fun heq => h1 (by subst heq; simp [Agent.within, Agent.cta?])) _

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂) (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  have h1' := congrArg (fun b => { b with mem := (σ₃.view a).mem }) h1
  dsimp only at h1'
  exact h1'.trans h2

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at *
  have h' := congrArg (fun b => { b with mem := (σ₁.view a).mem }) h
  dsimp only at h'
  exact h'.symm

private theorem writeLocalMap_segment_sound (c : Cta) (reg : RegionName)
    (readsSet writesSet : Set Addr) (val? : DistState → Nat → Option MemCell)
    (hplain : ∀ o, ViewName.address (.cta c) reg o = ⟨.global c.rank, reg, o⟩)
    (hdom : ∀ σ q, q ∈ writesSet ↔ q.space = .global c.rank ∧ q.region = reg ∧ (val? σ q.offset).isSome)
    (hdet : ∀ σ₁ σ₂, (∀ p ∈ readsSet, σ₁.cell p = σ₂.cell p) → ∀ o, val? σ₁ o = val? σ₂ o) :
    ({ agent := .cta c
       reads := fun _ => readsSet
       writes := fun _ => writesSet
       run := fun σ => some (writeLocalMap σ (.cta c) reg (val? σ)) } : Segment).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun q hq
    cases Option.some.inj hrun
    rw [writeLocalMap_cell σ c reg (val? σ) hplain q]
    split_ifs with hcond
    · cases hv : val? σ q.offset with
      | none => rfl
      | some v =>
        exact False.elim (hq ((hdom σ q).mpr ⟨hcond.1, hcond.2, by simp [hv]⟩))
    · rfl
  · intro σ σ' hrun
    cases Option.some.inj hrun
    exact ⟨⟨_, rfl⟩, fun b h1 _ => sameLocal_setView_other σ c b _ h1⟩
  · intro σ₁ σ₂ hEq hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases Option.some.inj hrun
    have hval := hdet σ₁ σ₂ hEq
    refine ⟨_, rfl, ?_, ?_⟩
    · intro q hq
      obtain ⟨hs, hr, hsome⟩ := (hdom σ₂ q).mp hq
      rw [writeLocalMap_cell σ₁ c reg (val? σ₁) hplain q,
          writeLocalMap_cell σ₂ c reg (val? σ₂) hplain q, hval q.offset,
          if_pos ⟨hs, hr⟩, if_pos ⟨hs, hr⟩]
      cases hv : val? σ₂ q.offset with
      | some _ => rfl
      | none => simp [hv] at hsome
    · exact sameLocal_trans (sameLocal_symm (sameLocal_setView_self σ₁ c _))
        (sameLocal_trans hloc (sameLocal_setView_self σ₂ c _))

private theorem plain_gemm (c : Cta) (o : Nat) :
    ViewName.address (.cta c) "grouped_gemm_out" o = ⟨.global c.rank, "grouped_gemm_out", o⟩ := rfl
private theorem plain_cnt (c : Cta) (o : Nat) :
    ViewName.address (.cta c) "gemm_counter" o = ⟨.global c.rank, "gemm_counter", o⟩ := rfl
private theorem plain_red (c : Cta) (o : Nat) :
    ViewName.address (.cta c) "symm_reduce_buffer" o = ⟨.global c.rank, "symm_reduce_buffer", o⟩ := rfl
private theorem plain_out (c : Cta) (o : Nat) :
    ViewName.address (.cta c) "symm_output_buffer" o = ⟨.global c.rank, "symm_output_buffer", o⟩ := rfl

/-- Empty no-op segment for agent `a`. -/
def emptySeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

theorem emptySeg_sound (a : Agent) : (emptySeg a).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun q _; cases Option.some.inj hrun; rfl
  · intro σ σ' hrun
    cases Option.some.inj hrun
    exact ⟨⟨σ.view a, (DistState.setView_view σ a).symm⟩, fun _ _ _ => rfl⟩
  · intro σ₁ σ₂ _ hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases Option.some.inj hrun
    exact ⟨σ₂, rfl, fun _ h => False.elim h, hloc⟩

/-- Read a real value from a cell (defaulting to `0` if not real-typed). -/
noncomputable def readReal (σ : DistState) (q : Addr) : ℝ :=
  match (σ.cell q).readAs .real with
  | some (some v) => v
  | _ => 0

theorem readReal_real (σ : DistState) (q : Addr) (v : ℝ) (h : σ.cell q = MemCell.real v) :
    readReal σ q = v := by
  simp [readReal, h, MemCell.real]

theorem readReal_nat (σ : DistState) (q : Addr) (n : Nat) (h : σ.cell q = .of .nat n) :
    readReal σ q = 0 := by
  simp [readReal, h, MemCell.readAs, MemCell.of]

/-- Producer GEMM payload store map: writes `grouped_gemm_out[(t * K + k) * N + (ch * BN + lc)]`
for every valid token `t : Fin ntokens` and chunk-local column `lc : Fin BN`. -/
noncomputable def prodStoreVal? (g : HostGeo) (inp : Inputs g)
    (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) (o : Nat) : Option MemCell :=
  let rowK := o / g.N
  let col := o % g.N
  let t := rowK / g.K
  let k' := rowK % g.K
  if ht : t < g.ntokens then
    if k' = k.val then
      if hcol : ch.val * g.BN ≤ col ∧ col < ch.val * g.BN + g.BN then
        some (MemCell.real (inp r ⟨t, ht⟩ k ch ⟨col - ch.val * g.BN, by omega⟩))
      else none
    else none
  else none

/-- Producer GEMM tile store segment for `(r, ch, k)`. -/
noncomputable def prodStoreSeg (g : HostGeo) (inp : Inputs g)
    (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) : Segment where
  agent := prod g r ch k
  reads _ := ∅
  writes _ :=
    { q | ∃ (t : Fin g.ntokens) (lc : Fin g.BN), q = gemmCell g r.val t.val k.val ch.val lc.val }
  run σ := some (writeLocalMap σ (prod g r ch k) "grouped_gemm_out" (prodStoreVal? g inp r ch k))

theorem prodStoreVal?_gemmOff (g : HostGeo) (inp : Inputs g)
    (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) (t : Fin g.ntokens) (lc : Fin g.BN) :
    prodStoreVal? g inp r ch k (gemmOff g t.val k.val ch.val lc.val) =
      some (MemCell.real (inp r t k ch lc)) := by
  have hcol : ch.val * g.BN + lc.val < g.N := col_lt_N g ch lc
  have hdivN : gemmOff g t.val k.val ch.val lc.val / g.N = t.val * g.K + k.val := by
    unfold gemmOff
    rw [Nat.mul_comm (t.val * g.K + k.val) g.N, Nat.mul_add_div g.N_pos,
      Nat.div_eq_of_lt hcol, Nat.add_zero]
  have hmodN : gemmOff g t.val k.val ch.val lc.val % g.N = ch.val * g.BN + lc.val := by
    unfold gemmOff
    rw [Nat.mul_comm (t.val * g.K + k.val) g.N, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol]
  have hdivK : (t.val * g.K + k.val) / g.K = t.val := by
    rw [Nat.mul_comm t.val g.K, Nat.mul_add_div g.hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  have hmodK : (t.val * g.K + k.val) % g.K = k.val := by
    rw [Nat.mul_comm t.val g.K, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
  unfold prodStoreVal?
  simp only [hdivN, hmodN, hdivK, hmodK, t.isLt, ↓reduceDIte, ↓reduceIte]
  have hrange : ch.val * g.BN ≤ ch.val * g.BN + lc.val ∧
      ch.val * g.BN + lc.val < ch.val * g.BN + g.BN := ⟨Nat.le_add_right _ _, by omega⟩
  rw [dif_pos hrange]
  congr 2
  have hfin : (⟨ch.val * g.BN + lc.val - ch.val * g.BN, by omega⟩ : Fin g.BN) = lc :=
    Fin.ext (Nat.add_sub_cancel_left _ _)
  exact congrArg (fun x => inp r t k ch x) hfin

theorem prodStoreVal?_isSome_iff (g : HostGeo) (inp : Inputs g)
    (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) (o : Nat) :
    (prodStoreVal? g inp r ch k o).isSome ↔
      ∃ (t : Fin g.ntokens) (lc : Fin g.BN), o = gemmOff g t.val k.val ch.val lc.val := by
  constructor
  · intro h
    unfold prodStoreVal? at h
    dsimp only at h
    split_ifs at h with ht hk hcol
    · refine ⟨⟨(o / g.N) / g.K, ht⟩, ⟨o % g.N - ch.val * g.BN, by omega⟩, ?_⟩
      unfold gemmOff
      dsimp only
      have hdmN := (Nat.div_add_mod' o g.N).symm
      have hdmK : (o / g.N) / g.K * g.K + k.val = o / g.N := by
        rw [← hk]; exact Nat.div_add_mod' (o / g.N) g.K
      rw [hdmK]
      omega
    all_goals simp at h
  · rintro ⟨t, lc, rfl⟩
    rw [prodStoreVal?_gemmOff]; rfl

theorem prodStoreSeg_cell (g : HostGeo) (inp : Inputs g)
    (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) (σ : DistState) (q : Addr) :
    (writeLocalMap σ (prod g r ch k) "grouped_gemm_out" (prodStoreVal? g inp r ch k)).cell q =
      if q.space = .global r.val ∧ q.region = "grouped_gemm_out" then
        match prodStoreVal? g inp r ch k q.offset with
        | some v => v
        | none => σ.cell q
      else σ.cell q :=
  writeLocalMap_cell σ ⟨r.val, [g.P + ch.val * g.K + k.val]⟩ "grouped_gemm_out"
    (prodStoreVal? g inp r ch k) (plain_gemm _) q

theorem prodStoreSeg_sound (g : HostGeo) (inp : Inputs g)
    (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    (prodStoreSeg g inp r ch k).FootprintSound := by
  apply writeLocalMap_segment_sound ⟨r.val, [g.P + ch.val * g.K + k.val]⟩ "grouped_gemm_out" _ _
    (fun _ => prodStoreVal? g inp r ch k) (plain_gemm _)
  · intro _ q
    simp only [Set.mem_setOf_eq, prodStoreVal?_isSome_iff]
    constructor
    · rintro ⟨t, lc, rfl⟩; exact ⟨rfl, rfl, t, lc, rfl⟩
    · rintro ⟨hs, hr, t, lc, ho⟩
      cases q; cases hs; cases hr; cases ho; exact ⟨t, lc, rfl⟩
  · intro _ _ _ _; rfl

/-- Producer counter plain reset segment (`D5:404`): resets `cntCell r ch` to `0`. -/
noncomputable def prodResetSeg (g : HostGeo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) : Segment where
  agent := prod g r ch k
  reads _ := ∅
  writes _ := {cntCell r.val ch.val}
  run σ := some (writeLocalMap σ (prod g r ch k) "gemm_counter"
    (fun o => if o = ch.val then some (.of .nat 0) else none))

theorem prodResetSeg_cell (g : HostGeo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K)
    (σ : DistState) (q : Addr) :
    (writeLocalMap σ (prod g r ch k) "gemm_counter"
      (fun o => if o = ch.val then some (.of .nat 0) else none)).cell q =
      if q = cntCell r.val ch.val then .of .nat 0 else σ.cell q := by
  unfold prod
  rw [writeLocalMap_cell σ ⟨r.val, [g.P + ch.val * g.K + k.val]⟩ "gemm_counter" _ (plain_cnt _) q]
  by_cases hq : q = cntCell r.val ch.val
  · subst hq; simp [cntCell]
  · rw [if_neg hq]
    split_ifs with h1 h2
    · exact False.elim (hq (by cases q; simp only [cntCell] at *; cases h1.1; cases h1.2; cases h2; rfl))
    · rfl
    · rfl

theorem prodResetSeg_sound (g : HostGeo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    (prodResetSeg g r ch k).FootprintSound := by
  apply writeLocalMap_segment_sound ⟨r.val, [g.P + ch.val * g.K + k.val]⟩ "gemm_counter" _ _
    (fun _ o => if o = ch.val then some (.of .nat 0) else none) (plain_cnt _)
  · intro _ q
    simp only [Set.mem_singleton_iff]
    constructor
    · rintro rfl; simp [cntCell]
    · rintro ⟨hs, hr, his⟩
      split_ifs at his with ho
      · cases q; cases hs; cases hr; cases ho; rfl
      · simp at his
  · intro _ _ _ _; rfl

/-- Consumer local top-k reduction cell map for `(r, p, ch)` under `cfg`. -/
noncomputable def consLocalReduceVal? (g : HostGeo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) (σ : DistState) (o : Nat) : Option MemCell :=
  let row := o / g.N
  let col := o % g.N
  if rowOwnedByCTABool g cfg p row && colActiveInChunkBool g cfg ch col then
    some (MemCell.real (∑ k : Fin g.K,
      readReal σ ⟨.global r.val, "grouped_gemm_out", (row * g.K + k.val) * g.N + col⟩))
  else none

/-- Consumer local top-k reduction read set for `(r, p, ch)` under `cfg`. -/
def consLocalReduceReads (g : HostGeo) (cfg : LaunchCfg) (r : Fin g.R) (p : Fin g.P)
    (ch : Fin g.C) : Set Addr :=
  { q | ∃ (row col : Nat) (k : Fin g.K),
      rowOwnedByCTA g cfg p row ∧ colActiveInChunk g cfg ch col ∧
      q = ⟨.global r.val, "grouped_gemm_out", (row * g.K + k.val) * g.N + col⟩ }

/-- Consumer local top-k reduction write set for `(r, p, ch)` under `cfg`. -/
def consLocalReduceWrites (g : HostGeo) (cfg : LaunchCfg) (r : Fin g.R) (p : Fin g.P)
    (ch : Fin g.C) : Set Addr :=
  { q | ∃ (row col : Nat),
      rowOwnedByCTA g cfg p row ∧ colActiveInChunk g cfg ch col ∧
      q = ⟨.global r.val, "symm_reduce_buffer", row * g.N + col⟩ }

/-- Consumer local top-k reduction segment (`D5:600–617`) for `(r, p, ch)` under `cfg`. -/
noncomputable def consLocalReduceSeg (g : HostGeo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) : Segment where
  agent := cons g r p
  reads _ := consLocalReduceReads g cfg r p ch
  writes _ := consLocalReduceWrites g cfg r p ch
  run σ := some (writeLocalMap σ (cons g r p) "symm_reduce_buffer"
    (consLocalReduceVal? g cfg r p ch σ))

theorem consLocalReduceVal?_isSome_iff (g : HostGeo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) (σ : DistState) (o : Nat) :
    (consLocalReduceVal? g cfg r p ch σ o).isSome ↔
      ∃ row col, rowOwnedByCTA g cfg p row ∧ colActiveInChunk g cfg ch col ∧
        o = row * g.N + col := by
  unfold consLocalReduceVal?
  dsimp only
  constructor
  · intro h
    split_ifs at h with hcond
    · rw [Bool.and_eq_true, rowOwnedByCTABool_eq_true_iff, colActiveInChunkBool_eq_true_iff] at hcond
      exact ⟨o / g.N, o % g.N, hcond.1, hcond.2, (Nat.div_add_mod' o g.N).symm⟩
    · simp at h
  · rintro ⟨row, col, hrow, hcol, rfl⟩
    have hdiv : (row * g.N + col) / g.N = row := by
      rw [Nat.mul_comm row g.N, Nat.mul_add_div g.N_pos, Nat.div_eq_of_lt hcol.1, Nat.add_zero]
    have hmod : (row * g.N + col) % g.N = col := by
      rw [Nat.mul_comm row g.N, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol.1]
    have hcond : (rowOwnedByCTABool g cfg p row && colActiveInChunkBool g cfg ch col) = true := by
      rw [Bool.and_eq_true, rowOwnedByCTABool_eq_true_iff, colActiveInChunkBool_eq_true_iff]
      exact ⟨hrow, hcol⟩
    simp [hdiv, hmod, hcond]

theorem consLocalReduceSeg_cell (g : HostGeo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) (σ : DistState) (q : Addr) :
    (writeLocalMap σ (cons g r p) "symm_reduce_buffer"
      (consLocalReduceVal? g cfg r p ch σ)).cell q =
      if q.space = .global r.val ∧ q.region = "symm_reduce_buffer" then
        match consLocalReduceVal? g cfg r p ch σ q.offset with
        | some v => v
        | none => σ.cell q
      else σ.cell q :=
  writeLocalMap_cell σ ⟨r.val, [p.val]⟩ "symm_reduce_buffer"
    (consLocalReduceVal? g cfg r p ch σ) (plain_red _) q

theorem consLocalReduceSeg_sound (g : HostGeo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
    (consLocalReduceSeg g cfg r p ch).FootprintSound := by
  apply writeLocalMap_segment_sound ⟨r.val, [p.val]⟩ "symm_reduce_buffer" _ _
    (consLocalReduceVal? g cfg r p ch) (plain_red _)
  · intro σ q
    simp only [consLocalReduceWrites, Set.mem_setOf_eq, consLocalReduceVal?_isSome_iff]
    constructor
    · rintro ⟨row, col, hrow, hcol, rfl⟩; exact ⟨rfl, rfl, row, col, hrow, hcol, rfl⟩
    · rintro ⟨hs, hr, row, col, hrow, hcol, ho⟩
      cases q; cases hs; cases hr; cases ho; exact ⟨row, col, hrow, hcol, rfl⟩
  · intro σ₁ σ₂ hEq o
    unfold consLocalReduceVal?
    dsimp only
    split_ifs with hcond
    · rw [Bool.and_eq_true, rowOwnedByCTABool_eq_true_iff, colActiveInChunkBool_eq_true_iff] at hcond
      congr 2
      refine Finset.sum_congr rfl fun k _ => ?_
      have hmem : (⟨.global r.val, "grouped_gemm_out",
          ((o / g.N) * g.K + k.val) * g.N + o % g.N⟩ : Addr) ∈
          consLocalReduceReads g cfg r p ch :=
        ⟨o / g.N, o % g.N, k, hcond.1, hcond.2, rfl⟩
      simp only [readReal, hEq _ hmem]
    · rfl

/-- Consumer cross-rank allreduce cell map for `(r, p, ch)` under `cfg`. -/
noncomputable def consAllReduceVal? (g : HostGeo) (cfg : LaunchCfg)
    (p : Fin g.P) (ch : Fin g.C) (σ : DistState) (o : Nat) : Option MemCell :=
  let row := o / g.N
  let col := o % g.N
  if rowOwnedByCTABool g cfg p row && colActiveInChunkBool g cfg ch col then
    some (MemCell.real (∑ peer : Fin g.R,
      readReal σ ⟨.global peer.val, "symm_reduce_buffer", row * g.N + col⟩))
  else none

/-- Consumer cross-rank allreduce read set for `(p, ch)` under `cfg`. -/
def consAllReduceReads (g : HostGeo) (cfg : LaunchCfg) (p : Fin g.P) (ch : Fin g.C) : Set Addr :=
  { q | ∃ (peer : Fin g.R) (row col : Nat),
      rowOwnedByCTA g cfg p row ∧ colActiveInChunk g cfg ch col ∧
      q = ⟨.global peer.val, "symm_reduce_buffer", row * g.N + col⟩ }

/-- Consumer cross-rank allreduce write set for `(r, p, ch)` under `cfg`. -/
def consAllReduceWrites (g : HostGeo) (cfg : LaunchCfg) (r : Fin g.R) (p : Fin g.P)
    (ch : Fin g.C) : Set Addr :=
  { q | ∃ (row col : Nat),
      rowOwnedByCTA g cfg p row ∧ colActiveInChunk g cfg ch col ∧
      q = ⟨.global r.val, "symm_output_buffer", row * g.N + col⟩ }

/-- Consumer cross-rank allreduce segment (`D5:629–646`) for `(r, p, ch)` under `cfg`. -/
noncomputable def consAllReduceSeg (g : HostGeo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) : Segment where
  agent := cons g r p
  reads _ := consAllReduceReads g cfg p ch
  writes _ := consAllReduceWrites g cfg r p ch
  run σ := some (writeLocalMap σ (cons g r p) "symm_output_buffer"
    (consAllReduceVal? g cfg p ch σ))

theorem consAllReduceVal?_isSome_iff (g : HostGeo) (cfg : LaunchCfg)
    (p : Fin g.P) (ch : Fin g.C) (σ : DistState) (o : Nat) :
    (consAllReduceVal? g cfg p ch σ o).isSome ↔
      ∃ row col, rowOwnedByCTA g cfg p row ∧ colActiveInChunk g cfg ch col ∧
        o = row * g.N + col := by
  unfold consAllReduceVal?
  dsimp only
  constructor
  · intro h
    split_ifs at h with hcond
    · rw [Bool.and_eq_true, rowOwnedByCTABool_eq_true_iff, colActiveInChunkBool_eq_true_iff] at hcond
      exact ⟨o / g.N, o % g.N, hcond.1, hcond.2, (Nat.div_add_mod' o g.N).symm⟩
    · simp at h
  · rintro ⟨row, col, hrow, hcol, rfl⟩
    have hdiv : (row * g.N + col) / g.N = row := by
      rw [Nat.mul_comm row g.N, Nat.mul_add_div g.N_pos, Nat.div_eq_of_lt hcol.1, Nat.add_zero]
    have hmod : (row * g.N + col) % g.N = col := by
      rw [Nat.mul_comm row g.N, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol.1]
    have hcond : (rowOwnedByCTABool g cfg p row && colActiveInChunkBool g cfg ch col) = true := by
      rw [Bool.and_eq_true, rowOwnedByCTABool_eq_true_iff, colActiveInChunkBool_eq_true_iff]
      exact ⟨hrow, hcol⟩
    simp [hdiv, hmod, hcond]

theorem consAllReduceSeg_cell (g : HostGeo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) (σ : DistState) (q : Addr) :
    (writeLocalMap σ (cons g r p) "symm_output_buffer"
      (consAllReduceVal? g cfg p ch σ)).cell q =
      if q.space = .global r.val ∧ q.region = "symm_output_buffer" then
        match consAllReduceVal? g cfg p ch σ q.offset with
        | some v => v
        | none => σ.cell q
      else σ.cell q :=
  writeLocalMap_cell σ ⟨r.val, [p.val]⟩ "symm_output_buffer"
    (consAllReduceVal? g cfg p ch σ) (plain_out _) q

theorem consAllReduceSeg_sound (g : HostGeo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
    (consAllReduceSeg g cfg r p ch).FootprintSound := by
  apply writeLocalMap_segment_sound ⟨r.val, [p.val]⟩ "symm_output_buffer" _ _
    (consAllReduceVal? g cfg p ch) (plain_out _)
  · intro σ q
    simp only [consAllReduceWrites, Set.mem_setOf_eq, consAllReduceVal?_isSome_iff]
    constructor
    · rintro ⟨row, col, hrow, hcol, rfl⟩; exact ⟨rfl, rfl, row, col, hrow, hcol, rfl⟩
    · rintro ⟨hs, hr, row, col, hrow, hcol, ho⟩
      cases q; cases hs; cases hr; cases ho; exact ⟨row, col, hrow, hcol, rfl⟩
  · intro σ₁ σ₂ hEq o
    unfold consAllReduceVal?
    dsimp only
    split_ifs with hcond
    · rw [Bool.and_eq_true, rowOwnedByCTABool_eq_true_iff, colActiveInChunkBool_eq_true_iff] at hcond
      congr 2
      refine Finset.sum_congr rfl fun peer _ => ?_
      have hmem : (⟨.global peer.val, "symm_reduce_buffer",
          (o / g.N) * g.N + o % g.N⟩ : Addr) ∈ consAllReduceReads g cfg p ch :=
        ⟨peer, o / g.N, o % g.N, hcond.1, hcond.2, rfl⟩
      simp only [readReal, hEq _ hmem]
    · rfl

/-- Negative control of the model, which omits `mask_n` (`D5:608`, `D5:635`) and fixes one N-tile
per chunk: mutating `tileCols? := some bn'` with `bn' > g.BN` causes chunk `0` and chunk `1` to
both include `reduceCell g r 0 1 0` in their `consLocalReduceSeg` write sets (and
`outCell g r 0 1 0` in their `consAllReduceSeg` write sets) on CTA `0`. This is a mutation of the
unmasked model, not source behavior (in the source, an oversized `BLOCK_SIZE_N` is masked by
`mask_n = offs_n < N_per_chunk` and does not overlap the next chunk). -/
theorem oversized_bn_overlaps_next_chunk (g : HostGeo) (hC2 : 2 ≤ g.C)
    (bn' : Nat) (hgt : g.BN < bn') (r : Fin g.R) :
    let cfg : LaunchCfg := { tileCols? := some bn' }
    let ch0 : Fin g.C := ⟨0, by omega⟩
    let ch1 : Fin g.C := ⟨1, by omega⟩
    let qRed := reduceCell g r.val 0 1 0
    let qOut := outCell g r.val 0 1 0
    (qRed ∈ consLocalReduceWrites g cfg r (pZero g) ch0 ∧
     qRed ∈ consLocalReduceWrites g cfg r (pZero g) ch1) ∧
    (qOut ∈ consAllReduceWrites g cfg r (pZero g) ch0 ∧
     qOut ∈ consAllReduceWrites g cfg r (pZero g) ch1) := by
  intro cfg ch0 ch1 qRed qOut
  have hrow : rowOwnedByCTA g cfg (pZero g) 0 := by
    refine ⟨Nat.mul_pos g.M_tiles_pos g.hBM, by simp [pZero], fun _ => g.hTok⟩
  have hcolLtN : g.BN < g.N := by
    change g.BN < g.C * g.BN
    have h2 : 2 * g.BN ≤ g.C * g.BN := Nat.mul_le_mul_right g.BN hC2
    have := g.hBN; omega
  have hcol0 : colActiveInChunk g cfg ch0 g.BN :=
    ⟨hcolLtN, by simp [ch0], by simp [cfg, effTileCols, ch0, hgt]⟩
  have hcol1 : colActiveInChunk g cfg ch1 g.BN :=
    ⟨hcolLtN, by simp [ch1], by simp [cfg, effTileCols, ch1]; omega⟩
  refine ⟨⟨⟨0, g.BN, hrow, hcol0, by simp [qRed, reduceCell, tokColOff]⟩,
           ⟨0, g.BN, hrow, hcol1, by simp [qRed, reduceCell, tokColOff]⟩⟩,
          ⟨⟨0, g.BN, hrow, hcol0, by simp [qOut, outCell, tokColOff]⟩,
           ⟨0, g.BN, hrow, hcol1, by simp [qOut, outCell, tokColOff]⟩⟩⟩

/-! #### Program counter, emissions, programs, and `Dist.Launch` -/

/-- Program counter for `hostConfigLaunch g`. -/
inductive PC (g : HostGeo) where
  | prodStore (ch : Fin g.C)
  | prodPublish (ch : Fin g.C)
  | prodReset (ch : Fin g.C)
  | prodDone
  | consGemmWait (ch : Fin g.C)
  | consLocalReduce (ch : Fin g.C)
  | consPreWait (ch : Fin g.C)
  | consPublish (ch : Fin g.C)
  | consPoll (ch : Fin g.C) (peer : Fin g.R)
  | consPostArrive (ch : Fin g.C)
  | consPostWait (ch : Fin g.C)
  | consAllReduce (ch : Fin g.C)
  deriving DecidableEq

/-- Counter RMW ordering: `.acqRel` when repaired, `.release` in the unrepaired source. -/
def counterOrder (repairCounter : Bool) : MemOrder :=
  if repairCounter then .acqRel else .release

/-- Producer counter RMW emission (`D5:401`). -/
def prodCounterEmit (repairCounter : Bool) (g : HostGeo) (r : Fin g.R) (ch : Fin g.C)
    (k : Fin g.K) : Emission where
  actor := prod g r ch k
  event := .access .update (cntCell r.val ch.val) (.atomic .gpu (counterOrder repairCounter))
  data := .update fun c =>
    match c.readAs .nat with
    | some n => .of .nat (n + 1)
    | none => .of .nat 1

/-- Producer ready-flag publication emission (`D5:403`). -/
def prodPublishEmit (g : HostGeo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) : Emission where
  actor := prod g r ch k
  event := .access .update (gemmDoneCell r.val ch.val) (.atomic .sys .release)
  data := .update fun c =>
    match c.readAs .nat with
    | some n => .of .nat (n + 1)
    | none => .of .nat 1

/-- Consumer wait on `gemmDoneCell r ch == 1` (`D5:594`). -/
def consGemmWaitEmit (g : HostGeo) (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) : Emission where
  actor := cons g r p
  event := .wait (.word (gemmDoneCell r.val ch.val)) .eq 1 (.atomic .gpu .acquire)
  data := .noValue

/-- Consumer `barrier_on_this_grid` arrival on `gridBar r` (`.gpu .release` `+1`). -/
def consBarArriveEmit (g : HostGeo) (r : Fin g.R) (p : Fin g.P) : Emission where
  actor := cons g r p
  event := .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  data := .noValue

/-- Consumer `barrier_on_this_grid` wait on `gridBar r ≥ thresh` (`.gpu .acquire`). -/
def consBarWaitEmit (g : HostGeo) (r : Fin g.R) (p : Fin g.P) (thresh : Nat) : Emission where
  actor := cons g r p
  event := .wait (gridBar r) .ge thresh (.atomic .gpu .acquire)
  data := .noValue

/-- Consumer `pid == 0` sys/release store `1` to `topkDoneCell r ch` (`D5:621`). -/
def consPublishEmit (g : HostGeo) (r : Fin g.R) (ch : Fin g.C) : Emission where
  actor := cons g r (pZero g)
  event := .access .store (topkDoneCell r.val ch.val) (.atomic .sys .release)
  data := .store (.of .nat 1)

/-- Consumer `pid == 0` sys/acquire poll `topkDoneCell peer ch == 1` (`D5:623–626`). -/
def consPollEmit (g : HostGeo) (r : Fin g.R) (ch : Fin g.C) (peer : Fin g.R) : Emission where
  actor := cons g r (pZero g)
  event := .wait (.word (topkDoneCell peer.val ch.val)) .eq 1 (.atomic .sys .acquire)
  data := .noValue

/-- Producer program for CTA `prod g r ch k`. -/
noncomputable def prodProg (g : HostGeo) (cfg : LaunchCfg) (inp : Inputs g)
    (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) : AgentProgram (PC g) where
  segment
    | .prodStore ch' => if ch' = ch then prodStoreSeg g inp r ch k else emptySeg (prod g r ch k)
    | .prodReset ch' => if ch' = ch then prodResetSeg g r ch k else emptySeg (prod g r ch k)
    | _ => emptySeg (prod g r ch k)
  next
    | .prodStore ch', _ =>
        if ch' = ch then
          .emitGroup (prodCounterEmit cfg.repairCounter g r ch k) [] fun vs =>
            match vs.head? with
            | some (some c) =>
                if c.readAs .nat = some (g.K - 1) then
                  if cfg.withProdPublish then .prodPublish ch else .prodReset ch
                else .prodDone
            | _ => .prodDone
        else .finish
    | .prodPublish ch', _ =>
        if ch' = ch then
          .emitGroup (prodPublishEmit g r ch k) [] fun _ => .prodReset ch
        else .finish
    | .prodReset _, _ => .finish
    | _, _ => .finish

/-- Consumer program for CTA `cons g r p`, looping sequentially across all `ch : Fin g.C`. -/
noncomputable def consProg (g : HostGeo) (cfg : LaunchCfg)
    (r : Fin g.R) (p : Fin g.P) : AgentProgram (PC g) where
  segment
    | .consLocalReduce ch => consLocalReduceSeg g cfg r p ch
    | .consAllReduce ch => consAllReduceSeg g cfg r p ch
    | _ => emptySeg (cons g r p)
  next
    | .consGemmWait ch, _ =>
        .emitGroup (consGemmWaitEmit g r p ch) [] fun _ => .consLocalReduce ch
    | .consLocalReduce ch, _ =>
        if cfg.withPreBarrier then
          .emitGroup (consBarArriveEmit g r p) [] fun _ => .consPreWait ch
        else if p = pZero g then
          .emitGroup (consPublishEmit g r ch) [] fun _ => .consPoll ch (rZero g)
        else if cfg.withPostBarrier then
          .emitGroup (consBarArriveEmit g r p) [] fun _ => .consPostWait ch
        else
          .finish
    | .consPreWait ch, _ =>
        .emitGroup (consBarWaitEmit g r p ((2 * ch.val + 1) * g.P)) [] fun _ =>
          if p = pZero g then .consPublish ch
          else if cfg.withPostBarrier then .consPostArrive ch
          else .consAllReduce ch
    | .consPublish ch, _ =>
        if p = pZero g then
          .emitGroup (consPublishEmit g r ch) [] fun _ => .consPoll ch (rZero g)
        else .finish
    | .consPoll ch peer, _ =>
        if p = pZero g then
          .emitGroup (consPollEmit g r ch peer) [] fun _ =>
            if h : peer.val + 1 < g.R then
              .consPoll ch ⟨peer.val + 1, h⟩
            else if cfg.withPostBarrier then .consPostArrive ch
            else .consAllReduce ch
        else .finish
    | .consPostArrive ch, _ =>
        .emitGroup (consBarArriveEmit g r p) [] fun _ => .consPostWait ch
    | .consPostWait ch, _ =>
        .emitGroup (consBarWaitEmit g r p
          ((if cfg.withPreBarrier then 2 * ch.val + 2 else ch.val + 1) * g.P)) [] fun _ =>
            .consAllReduce ch
    | .consAllReduce ch, _ =>
        if h : ch.val + 1 < g.C then
          .emitGroup (consGemmWaitEmit g r p ⟨ch.val + 1, h⟩) [] fun _ =>
            .consLocalReduce ⟨ch.val + 1, h⟩
        else .finish
    | _, _ => .finish

/-- Empty program for non-participating agents. -/
def idleProg (g : HostGeo) (a : Agent) : AgentProgram (PC g) where
  segment _ := emptySeg a
  next _ _ := .finish

/-- Roster of the `g.P` consumer CTAs on rank `r`. -/
def rankRoster (g : HostGeo) (r : Fin g.R) : List Agent :=
  (List.finRange g.P).map (cons g r)

theorem rankRoster_length (g : HostGeo) (r : Fin g.R) : (rankRoster g r).length = g.P := by
  simp [rankRoster]

theorem rankRoster_nodup (g : HostGeo) (r : Fin g.R) : (rankRoster g r).Nodup := by
  unfold rankRoster
  exact (List.nodup_finRange g.P).map fun _ _ h => (cons_inj h).2

theorem mem_rankRoster_iff (g : HostGeo) (r : Fin g.R) (a : Agent) :
    a ∈ rankRoster g r ↔ ∃ p : Fin g.P, a = cons g r p := by
  simp only [rankRoster, List.mem_map, List.mem_finRange, true_and, eq_comm]

theorem cons_mem_rankRoster (g : HostGeo) (r : Fin g.R) (p : Fin g.P) :
    cons g r p ∈ rankRoster g r :=
  (mem_rankRoster_iff g r (cons g r p)).mpr ⟨p, rfl⟩

/-- Single-counter grid-barrier roster for each rank `r : Fin g.R`. -/
def gridRoster (g : HostGeo) : Counter → Option (List Agent)
  | .rendezvous r => if hr : r < g.R then some (rankRoster g ⟨r, hr⟩) else none
  | _ => none

/-- Decode an agent into either a consumer `(r, p)` or a producer `(r, ch, k)`. -/
def decodeAgent (g : HostGeo) : Agent → Option ((Fin g.R × Fin g.P) ⊕ (Fin g.R × Fin g.C × Fin g.K))
  | .cta ⟨r, [coord]⟩ =>
      if hr : r < g.R then
        if hp : coord < g.P then
          some (.inl (⟨r, hr⟩, ⟨coord, hp⟩))
        else
          let rem := coord - g.P
          if hrem : rem < g.C * g.K then
            some (.inr (⟨r, hr⟩,
              ⟨rem / g.K, (Nat.div_lt_iff_lt_mul g.hK).mpr hrem⟩,
              ⟨rem % g.K, Nat.mod_lt rem g.hK⟩))
          else none
      else none
  | _ => none

theorem decodeAgent_cons (g : HostGeo) (r : Fin g.R) (p : Fin g.P) :
    decodeAgent g (cons g r p) = some (.inl (r, p)) := by
  simp [decodeAgent, cons, r.isLt, p.isLt]

theorem decodeAgent_prod (g : HostGeo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    decodeAgent g (prod g r ch k) = some (.inr (r, ch, k)) := by
  have hnotp : ¬ g.P + ch.val * g.K + k.val < g.P := by omega
  have hsub : g.P + ch.val * g.K + k.val - g.P = ch.val * g.K + k.val := by omega
  have hlt : ch.val * g.K + k.val < g.C * g.K := by
    have h1 : (ch.val + 1) * g.K ≤ g.C * g.K := Nat.mul_le_mul_right g.K ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hdiv : (ch.val * g.K + k.val) / g.K = ch.val := by
    rw [Nat.mul_comm, Nat.mul_add_div g.hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  have hmod : (ch.val * g.K + k.val) % g.K = k.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt k.isLt]
  unfold decodeAgent prod
  simp only [r.isLt, ↓reduceDIte, hnotp, hsub, hlt, hdiv, hmod]

theorem decodeAgent_eq_inl_iff (g : HostGeo) (a : Agent) (r : Fin g.R) (p : Fin g.P) :
    decodeAgent g a = some (.inl (r, p)) ↔ a = cons g r p := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => simp [decodeAgent] at h
      | cons coord rest =>
        cases rest with
        | cons _ _ => simp [decodeAgent] at h
        | nil =>
          dsimp only [decodeAgent] at h
          split_ifs at h with hr hp hrem
          · simp only [Option.some.injEq, Sum.inl.injEq, Prod.mk.injEq] at h
            rcases h with ⟨h1, h2⟩
            have hr' : rk = r.val := congrArg Fin.val h1
            have hp' : coord = p.val := congrArg Fin.val h2
            subst hr'; subst hp'; rfl
          · simp at h
    | _ => simp [decodeAgent] at h
  · rintro rfl; exact decodeAgent_cons g r p

theorem decodeAgent_eq_inr_iff (g : HostGeo) (a : Agent) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    decodeAgent g a = some (.inr (r, ch, k)) ↔ a = prod g r ch k := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => simp [decodeAgent] at h
      | cons coord rest =>
        cases rest with
        | cons _ _ => simp [decodeAgent] at h
        | nil =>
          dsimp only [decodeAgent] at h
          split_ifs at h with hr hp hrem
          · simp at h
          · simp only [Option.some.injEq, Sum.inr.injEq, Prod.mk.injEq] at h
            rcases h with ⟨h1, h2, h3⟩
            have hr' : rk = r.val := congrArg Fin.val h1
            have hch' : (coord - g.P) / g.K = ch.val := congrArg Fin.val h2
            have hk' : (coord - g.P) % g.K = k.val := congrArg Fin.val h3
            have hcoord : coord = g.P + ch.val * g.K + k.val := by
              have hdm := (Nat.div_add_mod' (coord - g.P) g.K).symm
              rw [hch', hk'] at hdm; omega
            subst hr'; subst hcoord; rfl
    | _ => simp [decodeAgent] at h
  · rintro rfl; exact decodeAgent_prod g r ch k

/-- Parametric host-configuration multi-token D5 `Dist.Launch` (`reach := .global`, matching
the NVLink-only D5 global visibility setting). -/
noncomputable def hostConfigLaunch (g : HostGeo) (cfg : LaunchCfg) (inp : Inputs g)
    (w : CellWrites) : Launch (PC g) where
  symm := isSymm
  reach := .global
  gridRank _ := 1
  roster := gridRoster g
  abstractInitial _ := 0
  cells := w
  start a :=
    match decodeAgent g a with
    | some (.inl _) => some (.consGemmWait (chZero g))
    | some (.inr (_, ch, _)) => some (.prodStore ch)
    | none => none
  program a :=
    match decodeAgent g a with
    | some (.inl (r, p)) => consProg g cfg r p
    | some (.inr (r, ch, k)) => prodProg g cfg inp r ch k
    | none => idleProg g a

/-- Repaired host-configuration multi-token D5 `Dist.Launch`. -/
noncomputable abbrev repHostConfigLaunch (g : HostGeo) (inp : Inputs g)
    (w : CellWrites) : Launch (PC g) :=
  hostConfigLaunch g repCfg inp w

@[simp] theorem start_cons (g : HostGeo) (cfg : LaunchCfg) (inp : Inputs g)
    (w : CellWrites) (r : Fin g.R) (p : Fin g.P) :
    (hostConfigLaunch g cfg inp w).start (cons g r p) = some (.consGemmWait (chZero g)) := by
  simp [hostConfigLaunch, decodeAgent_cons]

@[simp] theorem start_prod (g : HostGeo) (cfg : LaunchCfg) (inp : Inputs g)
    (w : CellWrites) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    (hostConfigLaunch g cfg inp w).start (prod g r ch k) = some (.prodStore ch) := by
  simp [hostConfigLaunch, decodeAgent_prod]

@[simp] theorem program_cons (g : HostGeo) (cfg : LaunchCfg) (inp : Inputs g)
    (w : CellWrites) (r : Fin g.R) (p : Fin g.P) :
    (hostConfigLaunch g cfg inp w).program (cons g r p) = consProg g cfg r p := by
  simp [hostConfigLaunch, decodeAgent_cons]

@[simp] theorem program_prod (g : HostGeo) (cfg : LaunchCfg) (inp : Inputs g)
    (w : CellWrites) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    (hostConfigLaunch g cfg inp w).program (prod g r ch k) = prodProg g cfg inp r ch k := by
  simp [hostConfigLaunch, decodeAgent_prod]

/-- Host prologue cleared-flags precondition (`D5:674–677`). -/
def ClearedFlags (g : HostGeo) (init : DistState) : Prop :=
  ∀ (r : Fin g.R) (ch : Fin g.C),
    init.cell (cntCell r.val ch.val) = .of .nat 0 ∧
    init.cell (gemmDoneCell r.val ch.val) = .of .nat 0 ∧
    init.cell (topkDoneCell r.val ch.val) = .of .nat 0

/-- Full postcondition of `repHostConfigLaunch g inp w`:
1. Every `(dst, t, ch, lc)` (`t < ntokens`) holds the exact signed S7.3 `Reference.output`;
2. Every `(r, t, ch, lc)` (`t < ntokens`) holds the exact local top-k sum in `symm_reduce_buffer`;
3. Every `(r, t, k, ch, lc)` holds `inp r t k ch lc` in `grouped_gemm_out`;
4. Every `(r, ch)` has `gemm_counter = 0`, `gemm_done_flag = 1`, `topk_done_ptr = 1`;
5. Every cell outside `WrittenByHostConfig g` — **including all masked tail rows `tok ≥ ntokens`** —
   retains its exact initial value. -/
def hostConfigPost (g : HostGeo) (inp : Inputs g) (init : DistState) (final : Config (PC g)) : Prop :=
  (∀ (r : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN),
    final.mem.cell (outCell g r.val t.val ch.val lc.val) =
      MemCell.real (expectedOutput g inp r t ch lc)) ∧
  (∀ (r : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN),
    final.mem.cell (reduceCell g r.val t.val ch.val lc.val) =
      MemCell.real (∑ k : Fin g.K, inp r t k ch lc)) ∧
  (∀ (r : Fin g.R) (t : Fin g.ntokens) (k : Fin g.K) (ch : Fin g.C) (lc : Fin g.BN),
    final.mem.cell (gemmCell g r.val t.val k.val ch.val lc.val) =
      MemCell.real (inp r t k ch lc)) ∧
  (∀ (r : Fin g.R) (ch : Fin g.C), final.mem.cell (cntCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r : Fin g.R) (ch : Fin g.C), final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
  (∀ (r : Fin g.R) (ch : Fin g.C), final.mem.cell (topkDoneCell r.val ch.val) = .of .nat 1) ∧
  (∀ q : Addr, ¬ WrittenByHostConfig g q → final.mem.cell q = init.cell q)

/-! ### Section 4: Unconditional 7-field `SoundLaunch` (`hostConfig_sound`) -/

/-- Control-flow stage of consumer CTA `(r, p)` across chunks `0 .. g.C - 1`. -/
inductive ConsStage (g : HostGeo) where
  | initReady
  | gemmWait (ch : Fin g.C)
  | localRed (ch : Fin g.C)
  | preArr (ch : Fin g.C)
  | preWaitReady (ch : Fin g.C)
  | preWait (ch : Fin g.C)
  | pubReady (ch : Fin g.C)
  | pub (ch : Fin g.C)
  | pollReady (ch : Fin g.C) (peer : Fin g.R)
  | poll (ch : Fin g.C) (peer : Fin g.R)
  | postArrReady (ch : Fin g.C)
  | postArr (ch : Fin g.C)
  | postWaitReady (ch : Fin g.C)
  | postWait (ch : Fin g.C)
  | arReady (ch : Fin g.C)
  | done
  deriving DecidableEq

/-- Number of barrier arrivals emitted by a consumer CTA at `st` (in `[0, 2 * g.C]`). -/
def ConsStage.barArrivals {g : HostGeo} : ConsStage g → Nat
  | .initReady => 0
  | .gemmWait ch => 2 * ch.val
  | .localRed ch => 2 * ch.val
  | .preArr ch => 2 * ch.val
  | .preWaitReady ch => 2 * ch.val + 1
  | .preWait ch => 2 * ch.val + 1
  | .pubReady ch => 2 * ch.val + 1
  | .pub ch => 2 * ch.val + 1
  | .pollReady ch _ => 2 * ch.val + 1
  | .poll ch _ => 2 * ch.val + 1
  | .postArrReady ch => 2 * ch.val + 1
  | .postArr ch => 2 * ch.val + 1
  | .postWaitReady ch => 2 * ch.val + 2
  | .postWait ch => 2 * ch.val + 2
  | .arReady ch => 2 * ch.val + 2
  | .done => 2 * g.C

/-- Number of barrier waits completed by a consumer CTA at `st`. -/
def ConsStage.barWaits {g : HostGeo} : ConsStage g → Nat
  | .initReady => 0
  | .gemmWait ch => 2 * ch.val
  | .localRed ch => 2 * ch.val
  | .preArr ch => 2 * ch.val
  | .preWaitReady ch => 2 * ch.val
  | .preWait ch => 2 * ch.val
  | .pubReady ch => 2 * ch.val + 1
  | .pub ch => 2 * ch.val + 1
  | .pollReady ch _ => 2 * ch.val + 1
  | .poll ch _ => 2 * ch.val + 1
  | .postArrReady ch => 2 * ch.val + 1
  | .postArr ch => 2 * ch.val + 1
  | .postWaitReady ch => 2 * ch.val + 1
  | .postWait ch => 2 * ch.val + 1
  | .arReady ch => 2 * ch.val + 2
  | .done => 2 * g.C

/-- Relation tying a consumer CTA's `Config.pc` to its `ConsStage g`. -/
def ConsAt (g : HostGeo) (r : Fin g.R) (p : Fin g.P) : Option (Cursor (PC g)) → ConsStage g → Prop
  | some (.ready (.consGemmWait ch)), .initReady => ch = chZero g
  | some (.waiting h [] k), .gemmWait ch =>
      h = consGemmWaitEmit g r p ch ∧ k = fun _ => .consLocalReduce ch
  | some (.ready (.consLocalReduce ch)), .localRed ch' => ch = ch'
  | some (.waiting h [] k), .preArr ch =>
      h = consBarArriveEmit g r p ∧ k = fun _ => .consPreWait ch
  | some (.ready (.consPreWait ch)), .preWaitReady ch' => ch = ch'
  | some (.waiting h [] k), .preWait ch =>
      h = consBarWaitEmit g r p ((2 * ch.val + 1) * g.P) ∧
      k = fun _ => if p = pZero g then .consPublish ch else .consPostArrive ch
  | some (.ready (.consPublish ch)), .pubReady ch' => ch = ch' ∧ p = pZero g
  | some (.waiting h [] k), .pub ch =>
      p = pZero g ∧ h = consPublishEmit g r ch ∧ k = fun _ => .consPoll ch (rZero g)
  | some (.ready (.consPoll ch peer)), .pollReady ch' peer' =>
      ch = ch' ∧ peer = peer' ∧ p = pZero g
  | some (.waiting h [] k), .poll ch peer =>
      p = pZero g ∧ h = consPollEmit g r ch peer ∧
      k = fun _ => if hlt : peer.val + 1 < g.R then .consPoll ch ⟨peer.val + 1, hlt⟩ else .consPostArrive ch
  | some (.ready (.consPostArrive ch)), .postArrReady ch' => ch = ch'
  | some (.waiting h [] k), .postArr ch =>
      h = consBarArriveEmit g r p ∧ k = fun _ => .consPostWait ch
  | some (.ready (.consPostWait ch)), .postWaitReady ch' => ch = ch'
  | some (.waiting h [] k), .postWait ch =>
      h = consBarWaitEmit g r p ((2 * ch.val + 2) * g.P) ∧ k = fun _ => .consAllReduce ch
  | some (.ready (.consAllReduce ch)), .arReady ch' => ch = ch'
  | none, .done => True
  | _, _ => False

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

private theorem trace_append_seg (h : History) (a : Agent) (rs ws : Set Addr) :
    (h ++ [Occurrence.segment a rs ws]).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? := by
  simp [Occurrence.event?]

private theorem trace_append_issued (h : History) (a : Agent) (e : Emission) :
    (h ++ [Occurrence.issued a e]).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ [(e.actor, e.event)] := by
  simp [Occurrence.event?]

private theorem trace_arrivals_append (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c =
      Trace.arrivals tr who c + if decide (x.1 = who ∧ x.2.bump?.map Bump.counter = some c) then 1 else 0 := by
  unfold Trace.arrivals
  rw [List.countP_append, List.countP_cons, List.countP_nil]
  split_ifs <;> omega

private theorem rosterDiscipline_append {P : Type} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (hrd : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post hsplit c hc
  cases post using List.reverseRecOn with
  | nil =>
    have hpair : tr = pre ∧ x = y := by simpa using hsplit
    rcases hpair with ⟨rfl, rfl⟩
    exact hnew c hc
  | append_singleton rest last =>
    have h1 : tr ++ [x] = (pre ++ y :: rest) ++ [last] := by
      rw [List.append_assoc, List.cons_append]; exact hsplit
    exact hrd pre y rest (List.append_inj_left' h1 rfl) c hc

/-- Control-only invariant from ANY initial `DistState`, proving M2 `RosterDiscipline`,
`nestedPath`, and `uniqueThreadPath` unconditionally for `repHostConfigLaunch`. -/
private structure ControlInv (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    (s : Config (PC g)) : Prop where
  pendingNil : s.pending = []
  otherNone : ∀ a, decodeAgent g a = none → s.pc a = none
  prodPc : ∀ r ch k, s.pc (prod g r ch k) = none ∨
    s.pc (prod g r ch k) = some (.ready (.prodStore ch)) ∨
    s.pc (prod g r ch k) = some (.waiting (prodCounterEmit true g r ch k) [] fun vs =>
      match vs.head? with
      | some (some c) => if c.readAs .nat = some (g.K - 1) then .prodPublish ch else .prodDone
      | _ => .prodDone) ∨
    s.pc (prod g r ch k) = some (.ready (.prodPublish ch)) ∨
    s.pc (prod g r ch k) = some (.waiting (prodPublishEmit g r ch k) [] fun _ => .prodReset ch) ∨
    s.pc (prod g r ch k) = some (.ready (.prodReset ch)) ∨
    s.pc (prod g r ch k) = some (.ready .prodDone)
  consStage : ∀ r p, ∃ st : ConsStage g,
    ConsAt g r p (s.pc (cons g r p)) st ∧
    Trace.arrivals s.trace (cons g r p) (gridBar r) = st.barArrivals ∧
    (∀ k, 1 ≤ k → k ≤ st.barWaits →
      (cons g r p, .wait (gridBar r) .ge (k * g.P) (.atomic .gpu .acquire)) ∈ s.trace)
  ownCta : ∀ x ∈ s.history, ∀ a, x.program? = some a →
    x.owner = a ∧ ∃ c : Cta, a = .cta c
  roster : RosterDiscipline (repHostConfigLaunch g inp w) s.trace

private theorem controlInv_init (g : HostGeo) (inp : Inputs g) (w : CellWrites) (init : DistState) :
    ControlInv g inp w ((repHostConfigLaunch g inp w).initial init) where
  pendingNil := rfl
  otherNone a ha := by simp [Launch.initial, repHostConfigLaunch, hostConfigLaunch, ha]
  prodPc r ch k := by
    right; left
    simp [Launch.initial, repHostConfigLaunch, start_prod]
  consStage r p := ⟨.initReady, by simp [Launch.initial, repHostConfigLaunch, start_cons, ConsAt],
    by simp [Launch.initial, Machine.trace, Trace.arrivals, ConsStage.barArrivals],
    fun k hk1 hk2 => by simp [ConsStage.barWaits] at hk2; omega⟩
  ownCta x hx := by simp [Launch.initial] at hx
  roster pre x post hsplit := by
    have : ([] : Trace) = pre ++ x :: post := hsplit
    simp at this

private theorem controlInv_seg_cons {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {s : Config (PC g)} {mem' : DistState} {r : Fin g.R} {p : Fin g.P} {rs ws : Set Addr}
    {cur' : Option (Cursor (PC g))} {st st' : ConsStage g}
    (hi : ControlInv g inp w s)
    (hArr : Trace.arrivals s.trace (cons g r p) (gridBar r) = st.barArrivals)
    (hW : ∀ m, 1 ≤ m → m ≤ st.barWaits →
      (cons g r p, .wait (gridBar r) .ge (m * g.P) (.atomic .gpu .acquire)) ∈ s.trace)
    (hAt' : ConsAt g r p cur' st')
    (hArrEq : st'.barArrivals = st.barArrivals)
    (hWEq : st'.barWaits = st.barWaits) :
    ControlInv g inp w { s with
      mem := mem'
      history := s.history ++ [Occurrence.segment (cons g r p) rs ws]
      pc := Function.update s.pc (cons g r p) cur' } := by
  have htr : ({ s with
      mem := mem'
      history := s.history ++ [Occurrence.segment (cons g r p) rs ws]
      pc := Function.update s.pc (cons g r p) cur' } : Config (PC g)).trace = s.trace :=
    trace_append_seg s.history (cons g r p) rs ws
  refine ⟨hi.pendingNil, ?_, ?_, ?_, ?_, by rw [htr]; exact hi.roster⟩
  · intro b hb
    dsimp only
    rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
    exact hi.otherNone b hb
  · intro r' ch' k'
    dsimp only
    rw [Function.update_of_ne (prod_ne_cons r' ch' k' r p)]
    exact hi.prodPc r' ch' k'
  · intro r' p'
    by_cases heq : r' = r ∧ p' = p
    · rcases heq with ⟨rfl, rfl⟩
      exact ⟨st', by simp [hAt'], by rw [htr, hArrEq]; exact hArr,
        fun m hm1 hm2 => by rw [htr]; exact hW m hm1 (by omega)⟩
    · dsimp only
      rw [Function.update_of_ne (fun h => heq (cons_inj h))]
      simpa [htr] using hi.consStage r' p'
  · intro x hx b hpb
    rcases List.mem_append.mp hx with hx | hx
    · exact hi.ownCta x hx b hpb
    · simp only [List.mem_singleton] at hx; subst hx
      simp only [Occurrence.program?, Option.some.injEq] at hpb; subst hpb
      exact ⟨rfl, ⟨r.val, [p.val]⟩, rfl⟩

private theorem controlInv_seg_prod {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {s : Config (PC g)} {mem' : DistState} {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K}
    {rs ws : Set Addr} {cur' : Option (Cursor (PC g))}
    (hi : ControlInv g inp w s)
    (hcur' : cur' = none ∨
      cur' = some (.ready (.prodStore ch)) ∨
      cur' = some (.waiting (prodCounterEmit true g r ch k) [] fun vs =>
        match vs.head? with
        | some (some c) => if c.readAs .nat = some (g.K - 1) then .prodPublish ch else .prodDone
        | _ => .prodDone) ∨
      cur' = some (.ready (.prodPublish ch)) ∨
      cur' = some (.waiting (prodPublishEmit g r ch k) [] fun _ => .prodReset ch) ∨
      cur' = some (.ready (.prodReset ch)) ∨
      cur' = some (.ready .prodDone)) :
    ControlInv g inp w { s with
      mem := mem'
      history := s.history ++ [Occurrence.segment (prod g r ch k) rs ws]
      pc := Function.update s.pc (prod g r ch k) cur' } := by
  have htr : ({ s with
      mem := mem'
      history := s.history ++ [Occurrence.segment (prod g r ch k) rs ws]
      pc := Function.update s.pc (prod g r ch k) cur' } : Config (PC g)).trace = s.trace :=
    trace_append_seg s.history (prod g r ch k) rs ws
  refine ⟨hi.pendingNil, ?_, ?_, ?_, ?_, by rw [htr]; exact hi.roster⟩
  · intro b hb
    dsimp only
    rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
    exact hi.otherNone b hb
  · intro r' ch' k'
    by_cases heq : r' = r ∧ ch' = ch ∧ k' = k
    · rcases heq with ⟨rfl, rfl, rfl⟩; simpa using hcur'
    · dsimp only
      rw [Function.update_of_ne (fun h => heq (prod_inj h))]
      exact hi.prodPc r' ch' k'
  · intro r' p'
    dsimp only
    rw [Function.update_of_ne (Ne.symm (prod_ne_cons r ch k r' p'))]
    simpa [htr] using hi.consStage r' p'
  · intro x hx b hpb
    rcases List.mem_append.mp hx with hx | hx
    · exact hi.ownCta x hx b hpb
    · simp only [List.mem_singleton] at hx; subst hx
      simp only [Occurrence.program?, Option.some.injEq] at hpb; subst hpb
      exact ⟨rfl, ⟨r.val, [g.P + ch.val * g.K + k.val]⟩, rfl⟩

private theorem controlInv_fire_cons {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {s : Config (PC g)} {mem' : DistState} {r : Fin g.R} {p : Fin g.P} {e : Emission}
    {cur' : Option (Cursor (PC g))} {st' : ConsStage g}
    (hi : ControlInv g inp w s)
    (heActor : e.actor = cons g r p)
    (hAt' : ConsAt g r p cur' st')
    (hArr' : Trace.arrivals (s.trace ++ [(e.actor, e.event)]) (cons g r p) (gridBar r) = st'.barArrivals)
    (hW' : ∀ m, 1 ≤ m → m ≤ st'.barWaits →
      (cons g r p, .wait (gridBar r) .ge (m * g.P) (.atomic .gpu .acquire)) ∈ s.trace ++ [(e.actor, e.event)])
    (hOtherArr : ∀ r' p', ¬ (r' = r ∧ p' = p) →
      Trace.arrivals (s.trace ++ [(e.actor, e.event)]) (cons g r' p') (gridBar r') =
        Trace.arrivals s.trace (cons g r' p') (gridBar r'))
    (hRoster : RosterDiscipline (repHostConfigLaunch g inp w) (s.trace ++ [(e.actor, e.event)])) :
    ControlInv g inp w {
      mem := mem'
      history := s.history ++ [Occurrence.issued (cons g r p) e]
      pending := s.pending
      pc := Function.update s.pc (cons g r p) cur' } := by
  have htr : ({
      mem := mem'
      history := s.history ++ [Occurrence.issued (cons g r p) e]
      pending := s.pending
      pc := Function.update s.pc (cons g r p) cur' } : Config (PC g)).trace =
      s.trace ++ [(e.actor, e.event)] :=
    trace_append_issued s.history (cons g r p) e
  refine ⟨hi.pendingNil, ?_, ?_, ?_, ?_, by rw [htr]; exact hRoster⟩
  · intro b hb
    dsimp only
    rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
    exact hi.otherNone b hb
  · intro r' ch' k'
    dsimp only
    rw [Function.update_of_ne (prod_ne_cons r' ch' k' r p)]
    exact hi.prodPc r' ch' k'
  · intro r' p'
    by_cases heq : r' = r ∧ p' = p
    · rcases heq with ⟨rfl, rfl⟩
      exact ⟨st', by simp [hAt'], by rw [htr]; exact hArr', fun m hm1 hm2 => by rw [htr]; exact hW' m hm1 hm2⟩
    · dsimp only
      rw [Function.update_of_ne (fun h => heq (cons_inj h))]
      obtain ⟨st₀, hAt₀, hArr₀, hW₀⟩ := hi.consStage r' p'
      exact ⟨st₀, hAt₀, by rw [htr, hOtherArr r' p' heq]; exact hArr₀,
        fun m hm1 hm2 => by rw [htr]; exact List.mem_append_left _ (hW₀ m hm1 hm2)⟩
  · intro x hx b hpb
    rcases List.mem_append.mp hx with hx | hx
    · exact hi.ownCta x hx b hpb
    · simp only [List.mem_singleton] at hx; subst hx
      simp only [Occurrence.program?, Option.some.injEq] at hpb; subst hpb
      exact ⟨by simp [Occurrence.owner, heActor], ⟨r.val, [p.val]⟩, rfl⟩

private theorem controlInv_fire_prod {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {s : Config (PC g)} {mem' : DistState} {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K} {e : Emission}
    {cur' : Option (Cursor (PC g))}
    (hi : ControlInv g inp w s)
    (heActor : e.actor = prod g r ch k)
    (hNoBump : e.event.bump? = none)
    (hNoWait : ∀ c cmp n m, e.event ≠ .wait c cmp n m)
    (hcur' : cur' = none ∨
      cur' = some (.ready (.prodStore ch)) ∨
      cur' = some (.waiting (prodCounterEmit true g r ch k) [] fun vs =>
        match vs.head? with
        | some (some c) => if c.readAs .nat = some (g.K - 1) then .prodPublish ch else .prodDone
        | _ => .prodDone) ∨
      cur' = some (.ready (.prodPublish ch)) ∨
      cur' = some (.waiting (prodPublishEmit g r ch k) [] fun _ => .prodReset ch) ∨
      cur' = some (.ready (.prodReset ch)) ∨
      cur' = some (.ready .prodDone)) :
    ControlInv g inp w {
      mem := mem'
      history := s.history ++ [Occurrence.issued (prod g r ch k) e]
      pending := s.pending
      pc := Function.update s.pc (prod g r ch k) cur' } := by
  have htr : ({
      mem := mem'
      history := s.history ++ [Occurrence.issued (prod g r ch k) e]
      pending := s.pending
      pc := Function.update s.pc (prod g r ch k) cur' } : Config (PC g)).trace =
      s.trace ++ [(e.actor, e.event)] :=
    trace_append_issued s.history (prod g r ch k) e
  refine ⟨hi.pendingNil, ?_, ?_, ?_, ?_, ?_⟩
  · intro b hb
    dsimp only
    rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
    exact hi.otherNone b hb
  · intro r' ch' k'
    by_cases heq : r' = r ∧ ch' = ch ∧ k' = k
    · rcases heq with ⟨rfl, rfl, rfl⟩; simpa using hcur'
    · dsimp only
      rw [Function.update_of_ne (fun h => heq (prod_inj h))]
      exact hi.prodPc r' ch' k'
  · intro r' p'
    dsimp only
    rw [Function.update_of_ne (Ne.symm (prod_ne_cons r ch k r' p'))]
    obtain ⟨st₀, hAt₀, hArr₀, hW₀⟩ := hi.consStage r' p'
    exact ⟨st₀, hAt₀, by rw [htr, trace_arrivals_append]; simpa [hNoBump] using hArr₀,
      fun m hm1 hm2 => by rw [htr]; exact List.mem_append_left _ (hW₀ m hm1 hm2)⟩
  · intro x hx b hpb
    rcases List.mem_append.mp hx with hx | hx
    · exact hi.ownCta x hx b hpb
    · simp only [List.mem_singleton] at hx; subst hx
      simp only [Occurrence.program?, Option.some.injEq] at hpb; subst hpb
      exact ⟨by simp [Occurrence.owner, heActor], ⟨r.val, [g.P + ch.val * g.K + k.val]⟩, rfl⟩
  · rw [htr]
    refine rosterDiscipline_append hi.roster fun c _ => ⟨?_, ?_⟩
    · intro b hb; rw [hNoBump] at hb; cases hb
    · intro cmp n m _ hw; exact absurd hw (hNoWait c cmp n m)

private theorem controlInv_step {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {s s' : Config (PC g)} {c : Choice}
    (hi : ControlInv g inp w s)
    (hs : step (repHostConfigLaunch g inp w) s c s') :
    ControlInv g inp w s' := by
  cases hs with
  | deliver hout _ _ _ _ _ _ =>
    rw [hi.pendingNil] at hout; simp at hout
  | @segment a pc seg mem' hpc hcode hown hacc hrun =>
    cases hdec : decodeAgent g a with
    | none => rw [hi.otherNone a hdec] at hpc; simp at hpc
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · have ha : a = cons g r p := (decodeAgent_eq_inl_iff g a r p).mp hdec
        subst ha
        obtain ⟨st, hAt, hArr, hW⟩ := hi.consStage r p
        rw [hpc] at hAt
        simp only [repHostConfigLaunch, program_cons]
        cases st with
        | initReady =>
          cases pc <;> simp [ConsAt] at hAt
          exact controlInv_seg_cons hi hArr hW (st' := .gemmWait (chZero g))
            (by simp [consProg, repCfg, hAt, Next.cursor, ConsAt])
            (by simp [ConsStage.barArrivals, chZero]) (by simp [ConsStage.barWaits, chZero])
        | localRed ch' =>
          cases pc <;> simp [ConsAt] at hAt
          exact controlInv_seg_cons hi hArr hW (st' := .preArr ch')
            (by simp [consProg, repCfg, hAt, Next.cursor, ConsAt]) rfl rfl
        | preWaitReady ch' =>
          cases pc <;> simp [ConsAt] at hAt
          exact controlInv_seg_cons hi hArr hW (st' := .preWait ch')
            (by simp [consProg, repCfg, hAt, Next.cursor, ConsAt]) rfl rfl
        | pubReady ch' =>
          cases pc <;> simp [ConsAt] at hAt
          rcases hAt with ⟨hch, hp0⟩
          exact controlInv_seg_cons hi hArr hW (st' := .pub ch')
            (by simp [consProg, repCfg, hch, hp0, Next.cursor, ConsAt]) rfl rfl
        | pollReady ch' peer' =>
          cases pc <;> simp [ConsAt] at hAt
          rcases hAt with ⟨hch, hpeer, hp0⟩
          exact controlInv_seg_cons hi hArr hW (st' := .poll ch' peer')
            (by simp [consProg, repCfg, hch, hpeer, hp0, Next.cursor, ConsAt]) rfl rfl
        | postArrReady ch' =>
          cases pc <;> simp [ConsAt] at hAt
          exact controlInv_seg_cons hi hArr hW (st' := .postArr ch')
            (by simp [consProg, repCfg, hAt, Next.cursor, ConsAt]) rfl rfl
        | postWaitReady ch' =>
          cases pc <;> simp [ConsAt] at hAt
          exact controlInv_seg_cons hi hArr hW (st' := .postWait ch')
            (by simp [consProg, repCfg, hAt, Next.cursor, ConsAt]) rfl rfl
        | arReady ch' =>
          cases pc <;> simp [ConsAt] at hAt
          by_cases hlt : ch'.val + 1 < g.C
          · exact controlInv_seg_cons hi hArr hW (st' := .gemmWait ⟨ch'.val + 1, hlt⟩)
              (by simp [consProg, repCfg, hAt, hlt, Next.cursor, ConsAt])
              (by simp [ConsStage.barArrivals]; omega) (by simp [ConsStage.barWaits]; omega)
          · have hCeq : ch'.val + 1 = g.C := by have := ch'.isLt; omega
            exact controlInv_seg_cons hi hArr hW (st' := .done)
              (by simp [consProg, repCfg, hAt, hlt, Next.cursor, ConsAt])
              (by simp [ConsStage.barArrivals]; omega) (by simp [ConsStage.barWaits]; omega)
        | gemmWait _ | preArr _ | preWait _ | pub _ | poll _ _ | postArr _ | postWait _ | done =>
          cases pc <;> simp [ConsAt] at hAt
      · have ha : a = prod g r ch k := (decodeAgent_eq_inr_iff g a r ch k).mp hdec
        subst ha
        simp only [repHostConfigLaunch, program_prod]
        rcases hi.prodPc r ch k with h | h | h | h | h | h | h <;> rw [hpc] at h <;>
          try (simp at h; done)
        · cases Option.some.inj h
          exact controlInv_seg_prod hi (by simp [prodProg, repCfg, Next.cursor])
        · cases Option.some.inj h
          exact controlInv_seg_prod hi (by simp [prodProg, repCfg, Next.cursor])
        · cases Option.some.inj h
          exact controlInv_seg_prod hi (by simp [prodProg, repCfg, Next.cursor])
        · cases Option.some.inj h
          exact controlInv_seg_prod hi (by simp [prodProg, repCfg, Next.cursor])
  | @fire a h t cont m' vs hpc hwithin hfire =>
    cases hdec : decodeAgent g a with
    | none => rw [hi.otherNone a hdec] at hpc; simp at hpc
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · have ha : a = cons g r p := (decodeAgent_eq_inl_iff g a r p).mp hdec
        subst ha
        obtain ⟨st, hAt, hArr, hW⟩ := hi.consStage r p
        rw [hpc] at hAt
        cases st with
        | gemmWait ch =>
          cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with | wait =>
            exact controlInv_fire_cons hi rfl (st' := .localRed ch)
              (by simp [ConsAt])
              (by rw [trace_arrivals_append]; simpa [consGemmWaitEmit, Event.bump?, ConsStage.barArrivals] using hArr)
              (fun m hm1 hm2 => List.mem_append_left _ (hW m hm1 hm2))
              (fun r' p' _ => by rw [trace_arrivals_append]; simp [consGemmWaitEmit, Event.bump?])
              (rosterDiscipline_append hi.roster fun c hc => ⟨
                fun b hb => by simp [consGemmWaitEmit, Event.bump?] at hb,
                fun cmp n m _ hw => by simp [consGemmWaitEmit] at hw; cases hw.1; simp [Counter.IsBarrier] at hc⟩)
        | preArr ch =>
          cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with | bump =>
            exact controlInv_fire_cons hi rfl (st' := .preWaitReady ch)
              (by simp [ConsAt])
              (by rw [trace_arrivals_append]
                  simp [consBarArriveEmit, Event.bump?, hArr, ConsStage.barArrivals])
              (fun m hm1 hm2 => List.mem_append_left _ (hW m hm1 hm2))
              (fun r' p' hne => by
                have hne' : cons g r p ≠ cons g r' p' := fun h => hne ⟨(cons_inj h).1.symm, (cons_inj h).2.symm⟩
                rw [trace_arrivals_append]
                simp only [consBarArriveEmit, Event.bump?, Option.map_some, hne', false_and,
                  decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero])
              (rosterDiscipline_append hi.roster fun c hc => ⟨
                fun b hb hbc => by
                  simp only [consBarArriveEmit, Event.bump?, Option.some.injEq] at hb
                  subst hb; subst hbc
                  refine ⟨rankRoster g r, .atomic .gpu .release,
                    by simp [repHostConfigLaunch, hostConfigLaunch, gridRoster, gridBar, r.isLt],
                    rankRoster_nodup g r, rfl, cons_mem_rankRoster g r p, rfl, ?_⟩
                  simp only [consBarArriveEmit]
                  rw [hArr]; simp only [ConsStage.barArrivals]
                  by_cases hch0 : ch.val = 0
                  · left; omega
                  · right; refine ⟨.atomic .gpu .acquire, ?_⟩
                    rw [rankRoster_length]; exact hW (2 * ch.val) (by omega) (by simp [ConsStage.barWaits]),
                fun cmp n m _ hw => by simp [consBarArriveEmit] at hw⟩)
        | preWait ch =>
          cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with | wait =>
            by_cases hp0 : p = pZero g
            · exact controlInv_fire_cons hi rfl (st' := .pubReady ch)
                (by simp [ConsAt, hp0])
                (by rw [trace_arrivals_append]; simpa [consBarWaitEmit, Event.bump?, ConsStage.barArrivals] using hArr)
                (fun m hm1 hm2 => by
                  simp only [ConsStage.barWaits] at hm2
                  by_cases hmeq : m = 2 * ch.val + 1
                  · subst hmeq; exact List.mem_append_right _ (by simp [consBarWaitEmit])
                  · exact List.mem_append_left _ (hW m hm1 (by simp [ConsStage.barWaits]; omega)))
                (fun r' p' _ => by rw [trace_arrivals_append]; simp [consBarWaitEmit, Event.bump?])
                (rosterDiscipline_append hi.roster fun c _ => ⟨
                  fun b hb => by simp [consBarWaitEmit, Event.bump?] at hb,
                  fun cmp n m _ hw hrost => by
                    simp only [consBarWaitEmit, Event.wait.injEq] at hw
                    rcases hw with ⟨rfl, rfl, rfl, rfl⟩
                    simp only [repHostConfigLaunch, hostConfigLaunch, gridRoster, gridBar, r.isLt,
                      ↓reduceDIte, Option.some.injEq] at hrost
                    subst hrost
                    simp only [consBarWaitEmit]
                    rw [hArr, rankRoster_length]
                    exact ⟨cons_mem_rankRoster g r p, trivial, by simp [ConsStage.barArrivals], rfl⟩⟩)
            · exact controlInv_fire_cons hi rfl (st' := .postArrReady ch)
                (by simp [ConsAt, hp0])
                (by rw [trace_arrivals_append]; simpa [consBarWaitEmit, Event.bump?, ConsStage.barArrivals] using hArr)
                (fun m hm1 hm2 => by
                  simp only [ConsStage.barWaits] at hm2
                  by_cases hmeq : m = 2 * ch.val + 1
                  · subst hmeq; exact List.mem_append_right _ (by simp [consBarWaitEmit])
                  · exact List.mem_append_left _ (hW m hm1 (by simp [ConsStage.barWaits]; omega)))
                (fun r' p' _ => by rw [trace_arrivals_append]; simp [consBarWaitEmit, Event.bump?])
                (rosterDiscipline_append hi.roster fun c _ => ⟨
                  fun b hb => by simp [consBarWaitEmit, Event.bump?] at hb,
                  fun cmp n m _ hw hrost => by
                    simp only [consBarWaitEmit, Event.wait.injEq] at hw
                    rcases hw with ⟨rfl, rfl, rfl, rfl⟩
                    simp only [repHostConfigLaunch, hostConfigLaunch, gridRoster, gridBar, r.isLt,
                      ↓reduceDIte, Option.some.injEq] at hrost
                    subst hrost
                    simp only [consBarWaitEmit]
                    rw [hArr, rankRoster_length]
                    exact ⟨cons_mem_rankRoster g r p, trivial, by simp [ConsStage.barArrivals], rfl⟩⟩)
        | pub ch =>
          cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨hp0, rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with | store =>
            exact controlInv_fire_cons hi (by simp [consPublishEmit, hp0]) (st' := .pollReady ch (rZero g))
              (by simp [ConsAt, hp0])
              (by rw [trace_arrivals_append]; simpa [consPublishEmit, Event.bump?, ConsStage.barArrivals] using hArr)
              (fun m hm1 hm2 => List.mem_append_left _ (hW m hm1 hm2))
              (fun r' p' _ => by rw [trace_arrivals_append]; simp [consPublishEmit, Event.bump?])
              (rosterDiscipline_append hi.roster fun c _ => ⟨
                fun b hb => by simp [consPublishEmit, Event.bump?] at hb,
                fun cmp n m _ hw => by simp [consPublishEmit] at hw⟩)
        | poll ch peer =>
          cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨hp0, rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with | wait =>
            by_cases hlt : peer.val + 1 < g.R
            · exact controlInv_fire_cons hi (by simp [consPollEmit, hp0]) (st' := .pollReady ch ⟨peer.val + 1, hlt⟩)
                (by simp [ConsAt, hp0, hlt])
                (by rw [trace_arrivals_append]; simpa [consPollEmit, Event.bump?, ConsStage.barArrivals] using hArr)
                (fun m hm1 hm2 => List.mem_append_left _ (hW m hm1 hm2))
                (fun r' p' _ => by rw [trace_arrivals_append]; simp [consPollEmit, Event.bump?])
                (rosterDiscipline_append hi.roster fun c hc => ⟨
                  fun b hb => by simp [consPollEmit, Event.bump?] at hb,
                  fun cmp n m _ hw => by simp [consPollEmit] at hw; cases hw.1; simp [Counter.IsBarrier] at hc⟩)
            · exact controlInv_fire_cons hi (by simp [consPollEmit, hp0]) (st' := .postArrReady ch)
                (by simp [ConsAt, hlt])
                (by rw [trace_arrivals_append]; simpa [consPollEmit, Event.bump?, ConsStage.barArrivals] using hArr)
                (fun m hm1 hm2 => List.mem_append_left _ (hW m hm1 hm2))
                (fun r' p' _ => by rw [trace_arrivals_append]; simp [consPollEmit, Event.bump?])
                (rosterDiscipline_append hi.roster fun c hc => ⟨
                  fun b hb => by simp [consPollEmit, Event.bump?] at hb,
                  fun cmp n m _ hw => by simp [consPollEmit] at hw; cases hw.1; simp [Counter.IsBarrier] at hc⟩)
        | postArr ch =>
          cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with | bump =>
            exact controlInv_fire_cons hi rfl (st' := .postWaitReady ch)
              (by simp [ConsAt])
              (by rw [trace_arrivals_append]
                  simp [consBarArriveEmit, Event.bump?, hArr, ConsStage.barArrivals])
              (fun m hm1 hm2 => List.mem_append_left _ (hW m hm1 hm2))
              (fun r' p' hne => by
                have hne' : cons g r p ≠ cons g r' p' := fun h => hne ⟨(cons_inj h).1.symm, (cons_inj h).2.symm⟩
                rw [trace_arrivals_append]
                simp only [consBarArriveEmit, Event.bump?, Option.map_some, hne', false_and,
                  decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero])
              (rosterDiscipline_append hi.roster fun c hc => ⟨
                fun b hb hbc => by
                  simp only [consBarArriveEmit, Event.bump?, Option.some.injEq] at hb
                  subst hb; subst hbc
                  refine ⟨rankRoster g r, .atomic .gpu .release,
                    by simp [repHostConfigLaunch, hostConfigLaunch, gridRoster, gridBar, r.isLt],
                    rankRoster_nodup g r, rfl, cons_mem_rankRoster g r p, rfl, ?_⟩
                  simp only [consBarArriveEmit]
                  right; refine ⟨.atomic .gpu .acquire, ?_⟩
                  rw [hArr, rankRoster_length]; exact hW (2 * ch.val + 1) (by omega) (by simp [ConsStage.barWaits]),
                fun cmp n m _ hw => by simp [consBarArriveEmit] at hw⟩)
        | postWait ch =>
          cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with | wait =>
            exact controlInv_fire_cons hi rfl (st' := .arReady ch)
              (by simp [ConsAt])
              (by rw [trace_arrivals_append]; simpa [consBarWaitEmit, Event.bump?, ConsStage.barArrivals] using hArr)
              (fun m hm1 hm2 => by
                simp only [ConsStage.barWaits] at hm2
                by_cases hmeq : m = 2 * ch.val + 2
                · subst hmeq; exact List.mem_append_right _ (by simp [consBarWaitEmit])
                · exact List.mem_append_left _ (hW m hm1 (by simp [ConsStage.barWaits]; omega)))
              (fun r' p' _ => by rw [trace_arrivals_append]; simp [consBarWaitEmit, Event.bump?])
              (rosterDiscipline_append hi.roster fun c _ => ⟨
                fun b hb => by simp [consBarWaitEmit, Event.bump?] at hb,
                fun cmp n m _ hw hrost => by
                  simp only [consBarWaitEmit, Event.wait.injEq] at hw
                  rcases hw with ⟨rfl, rfl, rfl, rfl⟩
                  simp only [repHostConfigLaunch, hostConfigLaunch, gridRoster, gridBar, r.isLt,
                    ↓reduceDIte, Option.some.injEq] at hrost
                  subst hrost
                  simp only [consBarWaitEmit]
                  rw [hArr, rankRoster_length]
                  exact ⟨cons_mem_rankRoster g r p, trivial, by simp [ConsStage.barArrivals], rfl⟩⟩)
        | initReady | localRed _ | preWaitReady _ | pubReady _ | pollReady _ _
        | postArrReady _ | postWaitReady _ | arReady _ | done =>
          simp [ConsAt] at hAt
      · have ha : a = prod g r ch k := (decodeAgent_eq_inr_iff g a r ch k).mp hdec
        subst ha
        rcases hi.prodPc r ch k with h | h | h | h | h | h | h <;> rw [hpc] at h <;>
          try (simp at h; done)
        · cases Option.some.inj h
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with | update =>
            refine controlInv_fire_prod hi rfl (by simp [prodCounterEmit, Event.bump?])
              (fun _ _ _ _ hw => by simp [prodCounterEmit] at hw) ?_
            simp only [List.head?_cons]
            split_ifs <;> simp
        · cases Option.some.inj h
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with | update =>
            exact controlInv_fire_prod hi rfl (by simp [prodPublishEmit, Event.bump?])
              (fun _ _ _ _ hw => by simp [prodPublishEmit] at hw) (by simp)

private theorem controlInv_run {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repHostConfigLaunch g inp w) ((repHostConfigLaunch g inp w).initial init) sched final) :
    ControlInv g inp w final := by
  have hgen : ∀ {s f : Config (PC g)} {sc : Schedule},
      ControlInv g inp w s → Run (repHostConfigLaunch g inp w) s sc f → ControlInv g inp w f := by
    intro s f sc hi hr
    induction hr with
    | nil _ => exact hi
    | cons hs _ ih => exact ih (controlInv_step hi hs)
  exact hgen (controlInv_init g inp w init) hrun

/-- **Unconditional 7-field `SoundLaunch` (`#1517` Part 2):**
Holds from any initial `DistState`, including M2 `RosterDiscipline` across all `2 * g.C`
cooperative grid barrier phases. -/
theorem hostConfig_sound (g : HostGeo) (inp : Inputs g) (w : CellWrites) :
    SoundLaunch (repHostConfigLaunch g inp w) where
  localNext a := by
    intro pc σ τ _ _
    cases hdec : decodeAgent g a with
    | none => simp [repHostConfigLaunch, hostConfigLaunch, hdec, idleProg]
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · simp only [repHostConfigLaunch, hostConfigLaunch, hdec]; cases pc <;> rfl
      · simp only [repHostConfigLaunch, hostConfigLaunch, hdec]; cases pc <;> rfl
  footprints a pc := by
    cases hdec : decodeAgent g a with
    | none => simpa [repHostConfigLaunch, hostConfigLaunch, hdec, idleProg] using emptySeg_sound a
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · simp only [repHostConfigLaunch, hostConfigLaunch, hdec]
        cases pc with
        | consLocalReduce ch' => exact consLocalReduceSeg_sound g repCfg r p ch'
        | consAllReduce ch' => exact consAllReduceSeg_sound g repCfg r p ch'
        | _ => exact emptySeg_sound (cons g r p)
      · simp only [repHostConfigLaunch, hostConfigLaunch, hdec]
        cases pc with
        | prodStore ch' =>
          dsimp only [prodProg]; split_ifs
          · exact prodStoreSeg_sound g inp r ch k
          · exact emptySeg_sound (prod g r ch k)
        | prodReset ch' =>
          dsimp only [prodProg]; split_ifs
          · exact prodResetSeg_sound g r ch k
          · exact emptySeg_sound (prod g r ch k)
        | _ => exact emptySeg_sound (prod g r ch k)
  pidLength a c hstart hcta := by
    cases a with
    | cta ct =>
      simp only [Agent.cta?, Option.some.injEq] at hcta; subst hcta
      cases hdec : decodeAgent g (.cta ct) with
      | none => simp [repHostConfigLaunch, hostConfigLaunch, hdec] at hstart
      | some res =>
        rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
        · have h := (decodeAgent_eq_inl_iff g (.cta ct) r p).mp hdec
          simp only [cons, Agent.cta.injEq] at h; rw [h]; rfl
        · have h := (decodeAgent_eq_inr_iff g (.cta ct) r ch k).mp hdec
          simp only [prod, Agent.cta.injEq] at h; rw [h]; rfl
    | group _ _ | thread _ _ _ =>
      simp [repHostConfigLaunch, hostConfigLaunch, decodeAgent] at hstart
    | rank _ => simp [Agent.cta?] at hcta
  groups a pc s h t k hnext := by
    cases hdec : decodeAgent g a with
    | none => simp [repHostConfigLaunch, hostConfigLaunch, hdec, idleProg] at hnext
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k'⟩
      · have ha : a = cons g r p := (decodeAgent_eq_inl_iff g a r p).mp hdec
        subst ha
        simp only [repHostConfigLaunch, program_cons] at hnext
        cases pc with
        | consGemmWait ch | consPreWait ch | consPostArrive ch | consPostWait ch =>
          simp only [consProg, Next.emitGroup.injEq] at hnext
          rcases hnext with ⟨rfl, rfl, _⟩
          exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
        | consLocalReduce ch =>
          simp only [consProg, repCfg, ↓reduceIte, Next.emitGroup.injEq] at hnext
          rcases hnext with ⟨rfl, rfl, _⟩
          exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
        | consPublish ch =>
          simp only [consProg, repCfg] at hnext
          by_cases hp0 : p = pZero g
          · simp only [hp0, ↓reduceIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; simp only [consPublishEmit, hp0]; exact actor_within_self _⟩
          · simp [hp0] at hnext
        | consPoll ch peer =>
          simp only [consProg, repCfg] at hnext
          by_cases hp0 : p = pZero g
          · simp only [hp0, ↓reduceIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; simp only [consPollEmit, hp0]; exact actor_within_self _⟩
          · simp [hp0] at hnext
        | consAllReduce ch =>
          simp only [consProg] at hnext
          by_cases hch : ch.val + 1 < g.C
          · simp only [hch, ↓reduceDIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
          · simp [hch] at hnext
        | _ => simp [consProg] at hnext
      · have ha : a = prod g r ch k' := (decodeAgent_eq_inr_iff g a r ch k').mp hdec
        subst ha
        simp only [repHostConfigLaunch, program_prod] at hnext
        cases pc with
        | prodStore ch' =>
          simp only [prodProg, repCfg] at hnext
          by_cases hch : ch' = ch
          · simp only [hch, ↓reduceIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
          · simp [hch] at hnext
        | prodPublish ch' =>
          simp only [prodProg] at hnext
          by_cases hch : ch' = ch
          · simp only [hch, ↓reduceIte, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact actor_within_self _⟩
          · simp [hch] at hnext
        | _ => simp [prodProg] at hnext
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    have hci := controlInv_run hrun
    have h1 := (hci.ownCta x hx a hpx).1
    have h2 := (hci.ownCta y hy a hpy).1
    rw [h1, h2]
    exact Or.inl (actor_within_self a)
  uniqueThreadPath s sched f hrun x hx _ _ ct grp tid hox _ a _ hpx _ := by
    have hci := controlInv_run hrun
    obtain ⟨h1, ⟨ct', h2⟩⟩ := hci.ownCta x hx a hpx
    rw [h1, h2] at hox
    cases hox
  rosters s sched f hrun := (controlInv_run hrun).roster

/-! ### Axiom Hygiene & Pinned Trust Assumptions for Launch/Tile Theorems -/

#axiomsClean hostTileAssignment_bijection
#axiomsClean hostTileAssignment_singleMTile_pid0
#axiomsClean mismatched_bn_breaks_partition
#axiomsClean tailRow_not_written
#axiomsClean oversized_bn_overlaps_next_chunk
#axiomsClean hostConfig_sound

/-- info: Trust assumptions used by hostTileAssignment_bijection:
  none -/
#guard_msgs in #print_trust_assumptions hostTileAssignment_bijection

/-- info: Trust assumptions used by hostTileAssignment_singleMTile_pid0:
  none -/
#guard_msgs in #print_trust_assumptions hostTileAssignment_singleMTile_pid0

/-- info: Trust assumptions used by mismatched_bn_breaks_partition:
  none -/
#guard_msgs in #print_trust_assumptions mismatched_bn_breaks_partition

/-- info: Trust assumptions used by tailRow_not_written:
  none -/
#guard_msgs in #print_trust_assumptions tailRow_not_written

/-- info: Trust assumptions used by oversized_bn_overlaps_next_chunk:
  none -/
#guard_msgs in #print_trust_assumptions oversized_bn_overlaps_next_chunk

/-- info: Trust assumptions used by hostConfig_sound:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_sound

end VeriTile.Bench.MoeReduceAR.HostConfigMultiToken
