import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import bench.dist.moe.moe_reduce_rs.Proofs.Reference
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 4: General Geometry Base

Parametric geometry, ring-indexing bijections, exact multi-CTA tile partitions
(for both the ring kernel's `reduce_topk_non_tma_kernel` at `moe_utils.py:413-438`,
covering the host's 6 ring CTAs/rank at `moe_reduce_rs_fixed.py:768`, and the A2A
kernel's 16-CTA scatter loop at `moe_reduce_rs_fixed.py:576-619`), multi-chunk
address layouts matching `moe_reduce_rs_fixed.py:79-82, 117-119, 667-685`, and
general `ReduceOrder` coverage / BF16 exactness lemmas.

**Scope honesty:** This module and its companion launches (`OtherGeomRing`,
`OtherGeomA2A`, `OtherGeomNegatives`) provide an abstract parametric `Dist.Launch`
model over arbitrary `D4Geom` (including `num_ranks > 2`, multiple tokens per rank,
`N > 1`, `N_CHUNKS > 1`, and `numRingCtas = 6`). They are **not** compiled from
Triton-distributed Python ASTs via the frontend (unlike the 2-rank `N = 1` compiled
slices in `A2AConsumer*` and `RingConsumer*`); source correspondence for the
indexing formulas is by manual inspection against `moe_reduce_rs_fixed.py` and
`moe_utils.py`.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeom

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators

/-! ## Arithmetic helpers for row-major indexing -/

private theorem mul_add_div_right {a b B : Nat} (hb : b < B) : (a * B + b) / B = a := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, Nat.zero_add]

private theorem mul_add_mod_right {a b B : Nat} (hb : b < B) : (a * B + b) % B = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

private theorem mul_add_inj {B a₁ b₁ a₂ b₂ : Nat} (hb₁ : b₁ < B) (hb₂ : b₂ < B)
    (h : a₁ * B + b₁ = a₂ * B + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have hq : (a₁ * B + b₁) / B = (a₂ * B + b₂) / B := congrArg (· / B) h
  rw [mul_add_div_right hb₁, mul_add_div_right hb₂] at hq
  have hr : (a₁ * B + b₁) % B = (a₂ * B + b₂) % B := congrArg (· % B) h
  rw [mul_add_mod_right hb₁, mul_add_mod_right hb₂] at hr
  exact ⟨hq, hr⟩

/-! ## Parametric D4 Geometry -/

/-- General geometry parameters for `moe_reduce_rs_fixed.py`, removing the
`num_ranks = 2, ntokens_per_rank = 1, N = 1, N_CHUNKS = 1, npid ≤ 2` restrictions. -/
structure D4Geom where
  /-- Number of intra-node ranks (`num_ranks ≥ 2`, e.g. 4 or 8). -/
  numRanks : Nat
  /-- Tokens owned per rank (`ntokens = numRanks * tokensPerRank`). -/
  tokensPerRank : Nat
  /-- Expert slots per token (`TOPK ≥ 1`). -/
  topk : Nat
  /-- Number of N-dimension pipeline chunks (`N_CHUNKS ≥ 1`). -/
  nChunks : Nat
  /-- Columns per chunk (`N_per_chunk = N // N_CHUNKS ≥ 1`). -/
  nPerChunk : Nat
  /-- Tile rows (`BLOCK_SIZE_M ≥ 1`). -/
  blockM : Nat
  /-- Tile columns (`BLOCK_SIZE_N ≥ 1`). -/
  blockN : Nat
  /-- Producer CTAs per `(rank, n_chunk)` group (`num_block_m * tiles_n_this_group ≥ 1`). -/
  numProdPerChunk : Nat
  /-- Ring consumer CTAs per rank (`moe_reduce_rs_fixed.py:768` launches `6`). -/
  numRingCtas : Nat
  /-- A2A consumer CTAs per rank (`moe_reduce_rs_fixed.py:741` launches `16`). -/
  numA2ACtas : Nat
  hRanks : 2 ≤ numRanks
  hTokens : 1 ≤ tokensPerRank
  hTopk : 1 ≤ topk
  hChunks : 1 ≤ nChunks
  hNPerChunk : 1 ≤ nPerChunk
  hBlockM : 1 ≤ blockM
  hBlockN : 1 ≤ blockN
  hProd : 1 ≤ numProdPerChunk
  hRingCtas : 1 ≤ numRingCtas
  hA2ACtas : 1 ≤ numA2ACtas

namespace D4Geom

variable (G : D4Geom)

/-- Total tokens across all ranks (`ntokens = num_ranks * ntokens_per_rank`). -/
def ntokens : Nat := G.numRanks * G.tokensPerRank

/-- Total hidden-dimension columns (`N = N_CHUNKS * N_per_chunk`). -/
def totalN : Nat := G.nChunks * G.nPerChunk

/-- Ceiling division `tl.cdiv(a, b)`. -/
def cdiv (a b : Nat) : Nat := (a + b - 1) / b

/-- `nblocks_m = tl.cdiv(ntokens_per_rank, BLOCK_SIZE_M)`. -/
def nBlocksM : Nat := cdiv G.tokensPerRank G.blockM

/-- `nblocks_n = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)`. -/
def nBlocksN : Nat := cdiv G.nPerChunk G.blockN

/-- `blocks_per_chunk_per_rank = nblocks_m * nblocks_n`. -/
def blocksPerChunkPerRank : Nat := G.nBlocksM * G.nBlocksN

theorem numRanks_pos : 0 < G.numRanks := by have := G.hRanks; omega
theorem tokensPerRank_pos : 0 < G.tokensPerRank := by have := G.hTokens; omega
theorem topk_pos : 0 < G.topk := by have := G.hTopk; omega
theorem nChunks_pos : 0 < G.nChunks := by have := G.hChunks; omega
theorem nPerChunk_pos : 0 < G.nPerChunk := by have := G.hNPerChunk; omega
theorem blockM_pos : 0 < G.blockM := by have := G.hBlockM; omega
theorem blockN_pos : 0 < G.blockN := by have := G.hBlockN; omega
theorem numProd_pos : 0 < G.numProdPerChunk := by have := G.hProd; omega
theorem numRingCtas_pos : 0 < G.numRingCtas := by have := G.hRingCtas; omega
theorem numA2ACtas_pos : 0 < G.numA2ACtas := by have := G.hA2ACtas; omega

theorem nBlocksM_pos : 0 < G.nBlocksM := by
  unfold nBlocksM cdiv
  have ht := G.hTokens
  have hb := G.hBlockM
  exact Nat.div_pos (by omega) hb

theorem nBlocksN_pos : 0 < G.nBlocksN := by
  unfold nBlocksN cdiv
  have hn := G.hNPerChunk
  have hb := G.hBlockN
  exact Nat.div_pos (by omega) hb

theorem blocksPerChunkPerRank_pos : 0 < G.blocksPerChunkPerRank :=
  Nat.mul_pos G.nBlocksM_pos G.nBlocksN_pos

theorem div_lt_cdiv {x a b : Nat} (hx : x < a) (hb : 0 < b) : x / b < cdiv a b := by
  unfold cdiv
  have h1 : x / b * b ≤ x := Nat.div_mul_le_self x b
  have h2 : (x / b + 1) * b ≤ a + b - 1 := by
    rw [Nat.add_mul, Nat.one_mul]
    omega
  exact Nat.lt_of_lt_of_le (Nat.lt_succ_self (x / b))
    ((Nat.le_div_iff_mul_le hb).mpr h2)

/-- Flat column index `ch * N_per_chunk + cl : Fin (N_CHUNKS * N_per_chunk)`. -/
def flatCol (ch : Fin G.nChunks) (cl : Fin G.nPerChunk) : Fin G.totalN :=
  ⟨ch.val * G.nPerChunk + cl.val, by
    unfold totalN
    have h1 : (ch.val + 1) * G.nPerChunk ≤ G.nChunks * G.nPerChunk :=
      Nat.mul_le_mul_right G.nPerChunk ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega⟩

/-- Recover chunk index from a flat column index. -/
def colChunk (col : Fin G.totalN) : Fin G.nChunks :=
  ⟨col.val / G.nPerChunk, Nat.div_lt_of_lt_mul (by
    rw [Nat.mul_comm]; exact col.isLt)⟩

/-- Recover in-chunk column offset from a flat column index. -/
def colLocal (col : Fin G.totalN) : Fin G.nPerChunk :=
  ⟨col.val % G.nPerChunk, Nat.mod_lt _ G.nPerChunk_pos⟩

theorem flatCol_inj {ch₁ ch₂ : Fin G.nChunks} {cl₁ cl₂ : Fin G.nPerChunk}
    (h : G.flatCol ch₁ cl₁ = G.flatCol ch₂ cl₂) : ch₁ = ch₂ ∧ cl₁ = cl₂ := by
  have hv : ch₁.val * G.nPerChunk + cl₁.val = ch₂.val * G.nPerChunk + cl₂.val :=
    congrArg Fin.val h
  obtain ⟨hq, hr⟩ := mul_add_inj cl₁.isLt cl₂.isLt hv
  exact ⟨Fin.ext hq, Fin.ext hr⟩

theorem flatCol_colChunk_colLocal (col : Fin G.totalN) :
    G.flatCol (G.colChunk col) (G.colLocal col) = col := by
  apply Fin.ext
  change (col.val / G.nPerChunk) * G.nPerChunk + col.val % G.nPerChunk = col.val
  rw [Nat.mul_comm]
  exact Nat.div_add_mod col.val G.nPerChunk

theorem colChunk_flatCol (ch : Fin G.nChunks) (cl : Fin G.nPerChunk) :
    G.colChunk (G.flatCol ch cl) = ch := by
  apply Fin.ext
  exact mul_add_div_right cl.isLt

theorem colLocal_flatCol (ch : Fin G.nChunks) (cl : Fin G.nPerChunk) :
    G.colLocal (G.flatCol ch cl) = cl := by
  apply Fin.ext
  exact mul_add_mod_right cl.isLt

/-! ## Ring Topology Indexing (`moe_reduce_rs_fixed.py:662, 678`) -/

/-- Next rank in the ring: `peer = (rank + 1) % num_ranks` (`moe_reduce_rs_fixed.py:662`). -/
def ringPeer (r : Fin G.numRanks) : Fin G.numRanks :=
  ⟨(r.val + 1) % G.numRanks, Nat.mod_lt _ G.numRanks_pos⟩

/-- Previous rank in the ring: `(rank + num_ranks - 1) % num_ranks`. -/
def ringPrev (r : Fin G.numRanks) : Fin G.numRanks :=
  ⟨(r.val + G.numRanks - 1) % G.numRanks, Nat.mod_lt _ G.numRanks_pos⟩

/-- Segment processed by rank `r` at round `rid`:
`segment = (rank - rid - 1 + num_ranks) % num_ranks` (`moe_reduce_rs_fixed.py:678`). -/
def ringSegment (r rid : Fin G.numRanks) : Fin G.numRanks :=
  ⟨(r.val + G.numRanks - (rid.val + 1)) % G.numRanks, Nat.mod_lt _ G.numRanks_pos⟩

/-- Unique rank that processes segment `seg` at round `rid`:
`(seg + rid + 1) % num_ranks`. -/
def ringRankAt (seg rid : Fin G.numRanks) : Fin G.numRanks :=
  ⟨(seg.val + rid.val + 1) % G.numRanks, Nat.mod_lt _ G.numRanks_pos⟩

/-- Unique round at which rank `r` processes segment `seg`:
`(r + num_ranks - seg - 1) % num_ranks`. -/
def ringRoundOf (r seg : Fin G.numRanks) : Fin G.numRanks :=
  ⟨(r.val + G.numRanks - (seg.val + 1)) % G.numRanks, Nat.mod_lt _ G.numRanks_pos⟩

theorem ringPeer_ringPrev (r : Fin G.numRanks) : G.ringPeer (G.ringPrev r) = r := by
  apply Fin.ext
  change ((r.val + G.numRanks - 1) % G.numRanks + 1) % G.numRanks = r.val
  have hr := r.isLt
  have hR := G.hRanks
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h1 : r.val + G.numRanks - 1 + 1 = r.val + G.numRanks := by omega
  rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hr]

theorem ringPrev_ringPeer (r : Fin G.numRanks) : G.ringPrev (G.ringPeer r) = r := by
  apply Fin.ext
  change ((r.val + 1) % G.numRanks + G.numRanks - 1) % G.numRanks = r.val
  have hr := r.isLt
  have hR := G.hRanks
  by_cases hlast : r.val + 1 = G.numRanks
  · rw [hlast, Nat.mod_self]
    have : 0 + G.numRanks - 1 = r.val := by omega
    rw [this, Nat.mod_eq_of_lt hr]
  · have hlt : r.val + 1 < G.numRanks := by omega
    rw [Nat.mod_eq_of_lt hlt]
    have : r.val + 1 + G.numRanks - 1 = r.val + G.numRanks := by omega
    rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt hr]

theorem ringPeer_ne_self (r : Fin G.numRanks) : G.ringPeer r ≠ r := by
  intro h
  have hv : (r.val + 1) % G.numRanks = r.val := congrArg Fin.val h
  have hr := r.isLt
  have hR := G.hRanks
  by_cases hlast : r.val + 1 = G.numRanks
  · rw [hlast, Nat.mod_self] at hv; omega
  · have hlt : r.val + 1 < G.numRanks := by omega
    rw [Nat.mod_eq_of_lt hlt] at hv; omega

theorem ringPeer_inj {r₁ r₂ : Fin G.numRanks} (h : G.ringPeer r₁ = G.ringPeer r₂) : r₁ = r₂ := by
  rw [← G.ringPrev_ringPeer r₁, ← G.ringPrev_ringPeer r₂, h]

theorem ringPrev_inj {r₁ r₂ : Fin G.numRanks} (h : G.ringPrev r₁ = G.ringPrev r₂) : r₁ = r₂ := by
  rw [← G.ringPeer_ringPrev r₁, ← G.ringPeer_ringPrev r₂, h]

/-- At the final round `rid = num_ranks - 1`, rank `r` processes its own segment `r`. -/
theorem ringSegment_last (r : Fin G.numRanks) :
    G.ringSegment r ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩ = r := by
  apply Fin.ext
  change (r.val + G.numRanks - (G.numRanks - 1 + 1)) % G.numRanks = r.val
  have hR := G.hRanks
  have hr := r.isLt
  have h1 : r.val + G.numRanks - (G.numRanks - 1 + 1) = r.val := by omega
  rw [h1, Nat.mod_eq_of_lt hr]

/-- Rank `ringRankAt seg rid` indeed processes `seg` at round `rid`. -/
theorem ringSegment_ringRankAt (seg rid : Fin G.numRanks) :
    G.ringSegment (G.ringRankAt seg rid) rid = seg := by
  apply Fin.ext
  change ((seg.val + rid.val + 1) % G.numRanks + G.numRanks - (rid.val + 1)) % G.numRanks = seg.val
  have hseg := seg.isLt
  have hrid := rid.isLt
  have hR := G.hRanks
  by_cases hwrap : seg.val + rid.val + 1 < G.numRanks
  · rw [Nat.mod_eq_of_lt hwrap]
    have h1 : seg.val + rid.val + 1 + G.numRanks - (rid.val + 1) = seg.val + G.numRanks := by omega
    rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hseg]
  · have hmod : (seg.val + rid.val + 1) % G.numRanks = seg.val + rid.val + 1 - G.numRanks := by
      have := Nat.mod_eq_sub_mod (by omega : G.numRanks ≤ seg.val + rid.val + 1)
      rw [this, Nat.mod_eq_of_lt (by omega)]
    rw [hmod]
    have h1 : seg.val + rid.val + 1 - G.numRanks + G.numRanks - (rid.val + 1) = seg.val := by omega
    rw [h1, Nat.mod_eq_of_lt hseg]

/-- Inverse of `ringSegment_ringRankAt`: rank `r` at round `rid` is `ringRankAt (ringSegment r rid) rid`. -/
theorem ringRankAt_ringSegment (r rid : Fin G.numRanks) :
    G.ringRankAt (G.ringSegment r rid) rid = r := by
  apply Fin.ext
  change ((r.val + G.numRanks - (rid.val + 1)) % G.numRanks + rid.val + 1) % G.numRanks = r.val
  have hr := r.isLt
  have hrid := rid.isLt
  have hR := G.hRanks
  rw [Nat.add_assoc, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h1 : r.val + G.numRanks - (rid.val + 1) + (rid.val + 1) = r.val + G.numRanks := by omega
  rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hr]

theorem ringSegment_ringRoundOf (r seg : Fin G.numRanks) :
    G.ringSegment r (G.ringRoundOf r seg) = seg := by
  apply Fin.ext
  change (r.val + G.numRanks - ((r.val + G.numRanks - (seg.val + 1)) % G.numRanks + 1)) % G.numRanks = seg.val
  have hr := r.isLt
  have hseg := seg.isLt
  have hR := G.hRanks
  by_cases hlt : r.val + G.numRanks - (seg.val + 1) < G.numRanks
  · rw [Nat.mod_eq_of_lt hlt]
    have h1 : r.val + G.numRanks - (r.val + G.numRanks - (seg.val + 1) + 1) = seg.val := by omega
    rw [h1, Nat.mod_eq_of_lt hseg]
  · have hmod : (r.val + G.numRanks - (seg.val + 1)) % G.numRanks =
        r.val + G.numRanks - (seg.val + 1) - G.numRanks := by
      have := Nat.mod_eq_sub_mod (by omega : G.numRanks ≤ r.val + G.numRanks - (seg.val + 1))
      rw [this, Nat.mod_eq_of_lt (by omega)]
    rw [hmod]
    have h1 : r.val + G.numRanks - (r.val + G.numRanks - (seg.val + 1) - G.numRanks + 1) =
        seg.val + G.numRanks := by omega
    rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hseg]

theorem ringRoundOf_ringSegment (r rid : Fin G.numRanks) :
    G.ringRoundOf r (G.ringSegment r rid) = rid :=
  G.ringSegment_ringRoundOf r rid

theorem ringSegment_inj_right {r rid₁ rid₂ : Fin G.numRanks}
    (h : G.ringSegment r rid₁ = G.ringSegment r rid₂) : rid₁ = rid₂ := by
  rw [← G.ringRoundOf_ringSegment r rid₁, ← G.ringRoundOf_ringSegment r rid₂, h]

theorem ringSegment_inj_left {r₁ r₂ rid : Fin G.numRanks}
    (h : G.ringSegment r₁ rid = G.ringSegment r₂ rid) : r₁ = r₂ := by
  rw [← G.ringRankAt_ringSegment r₁ rid, ← G.ringRankAt_ringSegment r₂ rid, h]

theorem ringRankAt_inj_right {seg rid₁ rid₂ : Fin G.numRanks}
    (h : G.ringRankAt seg rid₁ = G.ringRankAt seg rid₂) : rid₁ = rid₂ := by
  have h1 : G.ringRoundOf (G.ringRankAt seg rid₁) seg =
      G.ringRoundOf (G.ringRankAt seg rid₂) seg := congrArg (fun r => G.ringRoundOf r seg) h
  have h2 : ∀ rid : Fin G.numRanks, G.ringRoundOf (G.ringRankAt seg rid) seg = rid := fun rid => by
    have hs := G.ringSegment_ringRankAt seg rid
    have hr := G.ringRoundOf_ringSegment (G.ringRankAt seg rid) rid
    rw [hs] at hr
    exact hr
  rw [h2, h2] at h1
  exact h1

/-- Advancing one hop in the ring advances `rid` by 1 for fixed `seg`. -/
theorem ringPeer_ringRankAt (seg : Fin G.numRanks) (rid : Fin G.numRanks)
    (h : rid.val + 1 < G.numRanks) :
    G.ringPeer (G.ringRankAt seg rid) = G.ringRankAt seg ⟨rid.val + 1, h⟩ := by
  apply Fin.ext
  change ((seg.val + rid.val + 1) % G.numRanks + 1) % G.numRanks =
    (seg.val + (rid.val + 1) + 1) % G.numRanks
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  exact congrArg (· % G.numRanks) (by omega)

/-- Moving from `r` at round `rid` (`rid + 1 < R`) to `ringPeer r` at `rid + 1`
preserves the segment being accumulated. -/
theorem ringSegment_peer_succ (r : Fin G.numRanks) (rid : Fin G.numRanks)
    (h : rid.val + 1 < G.numRanks) :
    G.ringSegment (G.ringPeer r) ⟨rid.val + 1, h⟩ = G.ringSegment r rid := by
  have h1 : G.ringPeer r = G.ringRankAt (G.ringSegment r rid) ⟨rid.val + 1, h⟩ := by
    have hr := G.ringRankAt_ringSegment r rid
    conv_lhs => rw [← hr]
    exact G.ringPeer_ringRankAt (G.ringSegment r rid) rid h
  rw [h1]
  exact G.ringSegment_ringRankAt (G.ringSegment r rid) ⟨rid.val + 1, h⟩

/-- Predecessor form: if `rid > 0`, `ringPrev r` processed the same segment at round `rid - 1`. -/
theorem ringSegment_prev_pred (r : Fin G.numRanks) (rid : Fin G.numRanks) (hpos : 0 < rid.val) :
    G.ringSegment (G.ringPrev r) ⟨rid.val - 1, by have := rid.isLt; omega⟩ = G.ringSegment r rid := by
  have hlt : rid.val < G.numRanks := rid.isLt
  have hpred : rid.val - 1 < G.numRanks := by omega
  have hsucc : (rid.val - 1) + 1 < G.numRanks := by omega
  have h1 := G.ringSegment_peer_succ (G.ringPrev r) ⟨rid.val - 1, hpred⟩ hsucc
  rw [G.ringPeer_ringPrev] at h1
  have hrid : (⟨(rid.val - 1) + 1, hsucc⟩ : Fin G.numRanks) = rid := Fin.ext (by dsimp; omega)
  rw [hrid] at h1
  exact h1.symm

/-- At the final round `rid = num_ranks - 1`, `ringRankAt seg (R - 1) = seg`. -/
theorem ringRankAt_last (seg : Fin G.numRanks) :
    G.ringRankAt seg ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩ = seg := by
  apply Fin.ext
  change (seg.val + (G.numRanks - 1) + 1) % G.numRanks = seg.val
  have hR := G.hRanks
  have hseg := seg.isLt
  have h1 : seg.val + (G.numRanks - 1) + 1 = seg.val + G.numRanks := by omega
  rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hseg]

/-- Round 0 happens on `ringRankAt seg 0 = ringPeer seg`. -/
theorem ringRankAt_zero (seg : Fin G.numRanks) :
    G.ringRankAt seg ⟨0, G.numRanks_pos⟩ = G.ringPeer seg := by
  apply Fin.ext
  change (seg.val + 0 + 1) % G.numRanks = (seg.val + 1) % G.numRanks
  simp

/-- The ring reduction order for destination segment `seg`: sums contributions from
`ringRankAt seg 0`, `ringRankAt seg 1`, ..., `ringRankAt seg (numRanks - 1) = seg`. -/
def ringReduceOrder (seg : Fin G.numRanks) : ReduceOrder (Fin G.numRanks) :=
  ReduceOrder.ofList ((List.finRange G.numRanks).map (G.ringRankAt seg))

/-- The canonical rank order `0, 1, ..., numRanks - 1` used by host `torch.sum` in A2A. -/
def a2aReduceOrder : ReduceOrder (Fin G.numRanks) :=
  ReduceOrder.ofList (List.finRange G.numRanks)

/-- For every `numRanks ≥ 2` and destination `seg`, the ring summation order covers
every rank exactly once. -/
theorem ringReduceOrder_covers (seg : Fin G.numRanks) : (G.ringReduceOrder seg).Covers := by
  unfold ringReduceOrder ReduceOrder.Covers
  apply ReduceOrder.ofList_coversOn
  · exact (List.nodup_finRange G.numRanks).map (fun _ _ h => G.ringRankAt_inj_right h)
  · intro q
    simp only [List.mem_map, List.mem_finRange, true_and, Finset.mem_univ, iff_true]
    refine ⟨G.ringRoundOf q seg, ?_⟩
    have h := G.ringSegment_ringRoundOf q seg
    have h2 := G.ringRankAt_ringSegment q (G.ringRoundOf q seg)
    rw [h] at h2
    exact h2

/-- For every `numRanks ≥ 2`, the A2A host-sum order covers every rank exactly once. -/
theorem a2aReduceOrder_covers : G.a2aReduceOrder.Covers := by
  unfold a2aReduceOrder ReduceOrder.Covers
  apply ReduceOrder.ofList_coversOn (List.nodup_finRange G.numRanks)
  intro q; simp

/-- Ring prefix sum after rounds `0, ..., k` equals the partial sum of the ring list. -/
noncomputable def ringPartialSum (f : Fin G.numRanks → ℝ) (seg : Fin G.numRanks) (k : Nat) : ℝ :=
  ∑ i ∈ Finset.range (min (k + 1) G.numRanks),
    if h : i < G.numRanks then f (G.ringRankAt seg ⟨i, h⟩) else 0

theorem ringPartialSum_zero (f : Fin G.numRanks → ℝ) (seg : Fin G.numRanks) :
    G.ringPartialSum f seg 0 = f (G.ringRankAt seg ⟨0, G.numRanks_pos⟩) := by
  unfold ringPartialSum
  have h1 : min 1 G.numRanks = 1 := Nat.min_eq_left (by have := G.hRanks; omega)
  rw [h1, Finset.sum_range_one]
  simp [G.numRanks_pos]

theorem ringPartialSum_succ (f : Fin G.numRanks → ℝ) (seg : Fin G.numRanks)
    {k : Nat} (hk : k + 1 < G.numRanks) :
    G.ringPartialSum f seg (k + 1) =
      G.ringPartialSum f seg k + f (G.ringRankAt seg ⟨k + 1, hk⟩) := by
  unfold ringPartialSum
  have hm1 : min (k + 1) G.numRanks = k + 1 := Nat.min_eq_left (by omega)
  have hm2 : min (k + 1 + 1) G.numRanks = k + 2 := Nat.min_eq_left (by omega)
  rw [hm1, hm2, Finset.sum_range_succ, dif_pos hk]

theorem ringPartialSum_last (f : Fin G.numRanks → ℝ) (seg : Fin G.numRanks) :
    G.ringPartialSum f seg (G.numRanks - 1) = (G.ringReduceOrder seg).eval f := by
  rw [ReduceOrder.eval_eq_sum_of_covers f (G.ringReduceOrder_covers seg)]
  unfold ringPartialSum
  have hR := G.hRanks
  have hm : min (G.numRanks - 1 + 1) G.numRanks = G.numRanks := by
    rw [Nat.sub_add_cancel (by omega : 1 ≤ G.numRanks), Nat.min_self]
  rw [hm, Finset.sum_range]
  have hsum : (∑ i : Fin G.numRanks, if h : i.val < G.numRanks then f (G.ringRankAt seg ⟨i.val, h⟩) else 0) =
      ∑ i : Fin G.numRanks, f (G.ringRankAt seg i) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [i.isLt]
  rw [hsum]
  refine Fintype.sum_equiv
    { toFun := G.ringRankAt seg
      invFun := fun r => G.ringRoundOf r seg
      left_inv := fun rid => by
        have h := G.ringSegment_ringRankAt seg rid
        have h2 := G.ringRoundOf_ringSegment (G.ringRankAt seg rid) rid
        rw [h] at h2; exact h2
      right_inv := fun r => by
        have h := G.ringSegment_ringRoundOf r seg
        have h2 := G.ringRankAt_ringSegment r (G.ringRoundOf r seg)
        rw [h] at h2; exact h2 }
    _ _ (fun _ => rfl)

/-! ## Multi-CTA Tile Partitions (`moe_utils.py:415-426`, `moe_reduce_rs_fixed.py:581-606`) -/

/-- Unique tile index `(t / BLOCK_SIZE_M) * nblocks_n + (cl / BLOCK_SIZE_N)` in
`reduce_topk_non_tma_kernel` (`moe_utils.py:415-424`). -/
def ringTileOf (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) : Fin G.blocksPerChunkPerRank :=
  ⟨(t.val / G.blockM) * G.nBlocksN + (cl.val / G.blockN), by
    unfold blocksPerChunkPerRank
    have hm : t.val / G.blockM < G.nBlocksM := div_lt_cdiv t.isLt G.blockM_pos
    have hn : cl.val / G.blockN < G.nBlocksN := div_lt_cdiv cl.isLt G.blockN_pos
    have h1 : (t.val / G.blockM + 1) * G.nBlocksN ≤ G.nBlocksM * G.nBlocksN :=
      Nat.mul_le_mul_right G.nBlocksN hm
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega⟩

/-- Unique ring CTA `pid = tile % numRingCtas` (e.g. `% 6` for the host's 6 ring CTAs)
that writes cell `(t, cl)` in `reduce_topk_non_tma_kernel`. -/
def ringOwnerCta (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) : Fin G.numRingCtas :=
  ⟨(G.ringTileOf t cl).val % G.numRingCtas, Nat.mod_lt _ G.numRingCtas_pos⟩

/-- Direct transcription of the loop `for n in range(pid, nblocks, npid):` in
`reduce_topk_non_tma_kernel` (`moe_utils.py:418-428`): CTA `pid` touches `(t, cl)` iff
some iteration `n ≡ pid (mod numRingCtas)` has tile coordinates covering `(t, cl)`. -/
def ringCtaOwnsCell (pid : Fin G.numRingCtas)
    (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) : Prop :=
  ∃ n : Nat, n < G.blocksPerChunkPerRank ∧ n % G.numRingCtas = pid.val ∧
    (n / G.nBlocksN) * G.blockM ≤ t.val ∧ t.val < (n / G.nBlocksN + 1) * G.blockM ∧
    (n % G.nBlocksN) * G.blockN ≤ cl.val ∧ cl.val < (n % G.nBlocksN + 1) * G.blockN

/-- Exact characterization of the `reduce_topk_non_tma_kernel` loop: CTA `pid` writes
cell `(t, cl)` iff `pid = ringOwnerCta t cl`. -/
theorem ringCtaOwnsCell_iff (pid : Fin G.numRingCtas)
    (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    G.ringCtaOwnsCell pid t cl ↔ G.ringOwnerCta t cl = pid := by
  constructor
  · rintro ⟨n, _, hmod, htm1, htm2, hcn1, hcn2⟩
    have hqm : n / G.nBlocksN = t.val / G.blockM := by
      have h1 : n / G.nBlocksN ≤ t.val / G.blockM :=
        (Nat.le_div_iff_mul_le G.blockM_pos).mpr htm1
      have h2 : t.val / G.blockM < n / G.nBlocksN + 1 :=
        (Nat.div_lt_iff_lt_mul G.blockM_pos).mpr htm2
      omega
    have hqn : n % G.nBlocksN = cl.val / G.blockN := by
      have h1 : n % G.nBlocksN ≤ cl.val / G.blockN :=
        (Nat.le_div_iff_mul_le G.blockN_pos).mpr hcn1
      have h2 : cl.val / G.blockN < n % G.nBlocksN + 1 :=
        (Nat.div_lt_iff_lt_mul G.blockN_pos).mpr hcn2
      omega
    have hn : n = (G.ringTileOf t cl).val := by
      change n = (t.val / G.blockM) * G.nBlocksN + cl.val / G.blockN
      rw [← hqm, ← hqn, Nat.mul_comm]
      exact (Nat.div_add_mod n G.nBlocksN).symm
    apply Fin.ext
    change (G.ringTileOf t cl).val % G.numRingCtas = pid.val
    rw [← hn]
    exact hmod
  · intro heq
    have hcn_lt : cl.val / G.blockN < G.nBlocksN := div_lt_cdiv cl.isLt G.blockN_pos
    have hq : (G.ringTileOf t cl).val / G.nBlocksN = t.val / G.blockM :=
      mul_add_div_right hcn_lt
    have hr : (G.ringTileOf t cl).val % G.nBlocksN = cl.val / G.blockN :=
      mul_add_mod_right hcn_lt
    refine ⟨(G.ringTileOf t cl).val, (G.ringTileOf t cl).isLt, congrArg Fin.val heq, ?_, ?_, ?_, ?_⟩
    · rw [hq]; exact Nat.div_mul_le_self t.val G.blockM
    · rw [hq]
      have h := Nat.lt_div_mul_add (a := t.val) G.blockM_pos
      rw [Nat.add_mul, Nat.one_mul]
      exact h
    · rw [hr]; exact Nat.div_mul_le_self cl.val G.blockN
    · rw [hr]
      have h := Nat.lt_div_mul_add (a := cl.val) G.blockN_pos
      rw [Nat.add_mul, Nat.one_mul]
      exact h

/-- **Zero write-write overlap across ring CTAs** (in particular across all 6 ring CTAs/rank
at `moe_reduce_rs_fixed.py:768`): distinct CTAs never own the same `(t, cl)` cell. -/
theorem ringCta_disjoint {pid₁ pid₂ : Fin G.numRingCtas}
    (hne : pid₁ ≠ pid₂) (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    ¬ (G.ringCtaOwnsCell pid₁ t cl ∧ G.ringCtaOwnsCell pid₂ t cl) := by
  rintro ⟨h1, h2⟩
  rw [G.ringCtaOwnsCell_iff] at h1 h2
  exact hne (h1.symm.trans h2)

/-- **Complete coverage across ring CTAs**: every cell `(t, cl)` in every chunk is covered by
a unique ring CTA `pid : Fin G.numRingCtas`. -/
theorem ringCta_covers (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    ∃! pid : Fin G.numRingCtas, G.ringCtaOwnsCell pid t cl :=
  ⟨G.ringOwnerCta t cl, (G.ringCtaOwnsCell_iff _ t cl).mpr rfl,
    fun _ h => ((G.ringCtaOwnsCell_iff _ t cl).mp h).symm⟩

/-- Flat A2A tile index `peer * blocks_per_chunk_per_rank + bid` (`moe_reduce_rs_fixed.py:591-595`). -/
def a2aTileOf (peer : Fin G.numRanks) (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    Fin (G.numRanks * G.blocksPerChunkPerRank) :=
  ⟨peer.val * G.blocksPerChunkPerRank + (G.ringTileOf t cl).val, by
    have h1 : (peer.val + 1) * G.blocksPerChunkPerRank ≤ G.numRanks * G.blocksPerChunkPerRank :=
      Nat.mul_le_mul_right G.blocksPerChunkPerRank peer.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega⟩

/-- Unique A2A CTA `pid = i % npid` owning `(peer, t, cl)` (`moe_reduce_rs_fixed.py:591`). -/
def a2aOwnerCta (peer : Fin G.numRanks) (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    Fin G.numA2ACtas :=
  ⟨(G.a2aTileOf peer t cl).val % G.numA2ACtas, Nat.mod_lt _ G.numA2ACtas_pos⟩

/-- Direct transcription of the A2A loop `for i in range(pid, blocks_per_chunk_per_rank * num_ranks, npid):`
at `moe_reduce_rs_fixed.py:591-606`. -/
def a2aCtaOwnsCell (pid : Fin G.numA2ACtas) (peer : Fin G.numRanks)
    (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) : Prop :=
  ∃ i : Nat, i < G.numRanks * G.blocksPerChunkPerRank ∧ i % G.numA2ACtas = pid.val ∧
    i / G.blocksPerChunkPerRank = peer.val ∧
    let bid := i % G.blocksPerChunkPerRank
    (bid / G.nBlocksN) * G.blockM ≤ t.val ∧ t.val < (bid / G.nBlocksN + 1) * G.blockM ∧
    (bid % G.nBlocksN) * G.blockN ≤ cl.val ∧ cl.val < (bid % G.nBlocksN + 1) * G.blockN

theorem a2aCtaOwnsCell_iff (pid : Fin G.numA2ACtas) (peer : Fin G.numRanks)
    (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    G.a2aCtaOwnsCell pid peer t cl ↔ G.a2aOwnerCta peer t cl = pid := by
  constructor
  · rintro ⟨i, _, hmod, hpeer, htm1, htm2, hcn1, hcn2⟩
    set bid := i % G.blocksPerChunkPerRank
    have hqm : bid / G.nBlocksN = t.val / G.blockM := by
      have h1 : bid / G.nBlocksN ≤ t.val / G.blockM :=
        (Nat.le_div_iff_mul_le G.blockM_pos).mpr htm1
      have h2 : t.val / G.blockM < bid / G.nBlocksN + 1 :=
        (Nat.div_lt_iff_lt_mul G.blockM_pos).mpr htm2
      omega
    have hqn : bid % G.nBlocksN = cl.val / G.blockN := by
      have h1 : bid % G.nBlocksN ≤ cl.val / G.blockN :=
        (Nat.le_div_iff_mul_le G.blockN_pos).mpr hcn1
      have h2 : cl.val / G.blockN < bid % G.nBlocksN + 1 :=
        (Nat.div_lt_iff_lt_mul G.blockN_pos).mpr hcn2
      omega
    have hbid : bid = (G.ringTileOf t cl).val := by
      change bid = (t.val / G.blockM) * G.nBlocksN + cl.val / G.blockN
      rw [← hqm, ← hqn, Nat.mul_comm]
      exact (Nat.div_add_mod bid G.nBlocksN).symm
    have hi : i = (G.a2aTileOf peer t cl).val := by
      change i = peer.val * G.blocksPerChunkPerRank + (G.ringTileOf t cl).val
      rw [← hpeer, ← hbid, Nat.mul_comm]
      exact (Nat.div_add_mod i G.blocksPerChunkPerRank).symm
    apply Fin.ext
    change (G.a2aTileOf peer t cl).val % G.numA2ACtas = pid.val
    rw [← hi]
    exact hmod
  · intro heq
    have hlt := (G.a2aTileOf peer t cl).isLt
    have hpeer : (G.a2aTileOf peer t cl).val / G.blocksPerChunkPerRank = peer.val :=
      mul_add_div_right (G.ringTileOf t cl).isLt
    have hbid : (G.a2aTileOf peer t cl).val % G.blocksPerChunkPerRank = (G.ringTileOf t cl).val :=
      mul_add_mod_right (G.ringTileOf t cl).isLt
    obtain ⟨n, _, _, htm1, htm2, hcn1, hcn2⟩ :=
      (G.ringCtaOwnsCell_iff (G.ringOwnerCta t cl) t cl).mpr rfl
    have hn : n = (G.ringTileOf t cl).val := by
      have hqm : n / G.nBlocksN = t.val / G.blockM := by
        have h1 : n / G.nBlocksN ≤ t.val / G.blockM :=
          (Nat.le_div_iff_mul_le G.blockM_pos).mpr htm1
        have h2 : t.val / G.blockM < n / G.nBlocksN + 1 :=
          (Nat.div_lt_iff_lt_mul G.blockM_pos).mpr htm2
        omega
      have hqn : n % G.nBlocksN = cl.val / G.blockN := by
        have h1 : n % G.nBlocksN ≤ cl.val / G.blockN :=
          (Nat.le_div_iff_mul_le G.blockN_pos).mpr hcn1
        have h2 : cl.val / G.blockN < n % G.nBlocksN + 1 :=
          (Nat.div_lt_iff_lt_mul G.blockN_pos).mpr hcn2
        omega
      change n = (t.val / G.blockM) * G.nBlocksN + cl.val / G.blockN
      rw [← hqm, ← hqn, Nat.mul_comm]
      exact (Nat.div_add_mod n G.nBlocksN).symm
    subst hn
    refine ⟨(G.a2aTileOf peer t cl).val, hlt, congrArg Fin.val heq, hpeer, ?_, ?_, ?_, ?_⟩
    · simpa only [hbid] using htm1
    · simpa only [hbid] using htm2
    · simpa only [hbid] using hcn1
    · simpa only [hbid] using hcn2

/-- **Zero write-write overlap across A2A CTAs** (including the host's 16 CTAs/rank). -/
theorem a2aCta_disjoint {pid₁ pid₂ : Fin G.numA2ACtas}
    (hne : pid₁ ≠ pid₂) (peer : Fin G.numRanks) (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    ¬ (G.a2aCtaOwnsCell pid₁ peer t cl ∧ G.a2aCtaOwnsCell pid₂ peer t cl) := by
  rintro ⟨h1, h2⟩
  rw [G.a2aCtaOwnsCell_iff] at h1 h2
  exact hne (h1.symm.trans h2)

/-- **Complete coverage across A2A CTAs**: every `(peer, t, cl)` cell in every chunk is
covered by a unique A2A CTA `pid : Fin G.numA2ACtas`. -/
theorem a2aCta_covers (peer : Fin G.numRanks) (t : Fin G.tokensPerRank) (cl : Fin G.nPerChunk) :
    ∃! pid : Fin G.numA2ACtas, G.a2aCtaOwnsCell pid peer t cl :=
  ⟨G.a2aOwnerCta peer t cl, (G.a2aCtaOwnsCell_iff _ peer t cl).mpr rfl,
    fun _ h => ((G.a2aCtaOwnsCell_iff _ peer t cl).mp h).symm⟩

/-- Producer CTA assignment within a `(rank, n_chunk)` group: partitions all cells
`(seg, t, slot, cl)` of chunk `ch` disjointly across `Fin G.numProdPerChunk`. -/
def prodOwnerCta (seg : Fin G.numRanks) (t : Fin G.tokensPerRank)
    (slot : Fin G.topk) (cl : Fin G.nPerChunk) : Fin G.numProdPerChunk :=
  ⟨(((seg.val * G.tokensPerRank + t.val) * G.topk + slot.val) * G.nPerChunk + cl.val) %
    G.numProdPerChunk, Nat.mod_lt _ G.numProd_pos⟩

/-! ## Multi-Rank, Multi-Token, Multi-N, Multi-Chunk Physical Address Layout

Matches `moe_reduce_rs_fixed.py`:
- `gemm_out` shape `[ntokens * topk, N]` (`:940`)
- `gemm_counter` shape `[n_chunks_max]` (`:117`)
- `gemm_done_flag` shape `[n_chunks_max]` (`:118`)
- `rs_counter` shape `[n_chunks_max * world_size]` (`:119, 668`)
- `symm_barrier` shape `[n_chunks_max * num_ranks]` (`:79, 669` for ring; `num_ranks` at `:622` for A2A)
- `symm_reduced_topk` shape `[ntokens, N]` (`:82, 679, 684, 612`)
- `moe_out` shape `[ntokens_per_rank, N]` (`:631, 675, 946`)
-/

/-- Symmetric-heap predicate matching `MoEReduceRSContext.__post_init__` (`:79-82`). -/
def isSymm (reg : RegionName) : Bool :=
  reg == "symm_reduced_topk" || reg == "symm_barrier"

/-- Local grouped-GEMM output cell `(seg, t, slot, ch, cl)` on rank `r`. -/
def gemmAddr (r seg : Fin G.numRanks) (t : Fin G.tokensPerRank)
    (slot : Fin G.topk) (ch : Fin G.nChunks) (cl : Fin G.nPerChunk) : Addr :=
  ⟨.global r.val, "gemm_out",
    ((seg.val * G.tokensPerRank + t.val) * G.topk + slot.val) * G.totalN + (G.flatCol ch cl).val⟩

/-- Local int32 last-tile producer counter `gemm_counter[ch]` on rank `r` (`:117`). -/
def cntAddr (r : Fin G.numRanks) (ch : Fin G.nChunks) : Addr :=
  ⟨.global r.val, "gemm_counter", ch.val⟩

/-- Local int32 producer ready flag `gemm_done_flag[ch]` on rank `r` (`:118`). -/
def flagAddr (r : Fin G.numRanks) (ch : Fin G.nChunks) : Addr :=
  ⟨.global r.val, "gemm_done_flag", ch.val⟩

/-- Local int32 ring CTA arrival counter `rs_counter[num_ranks * ch + seg]` (`:119, 668`). -/
def rsCntAddr (r : Fin G.numRanks) (ch : Fin G.nChunks) (seg : Fin G.numRanks) : Addr :=
  ⟨.global r.val, "rs_counter", ch.val * G.numRanks + seg.val⟩

/-- Symmetric ring ready signal `symm_barrier[num_ranks * ch + seg]` on `dst` (`:79, 669`). -/
def symmSigAddr (dst : Fin G.numRanks) (ch : Fin G.nChunks) (seg : Fin G.numRanks) : Addr :=
  ⟨.global dst.val, "symm_barrier", ch.val * G.numRanks + seg.val⟩

/-- Symmetric K11 intra-node CAS barrier slot `symm_barrier[src]` on `dst` (`:622`). -/
def k11Addr (dst src : Fin G.numRanks) : Addr :=
  ⟨.global dst.val, "symm_barrier", src.val⟩

/-- Symmetric reduce-scatter buffer cell `symm_reduced_topk[seg * tokensPerRank + t, ch * nPerChunk + cl]`
on rank `dst` (`:82, 612, 679, 684`). -/
def symmBufAddr (dst seg : Fin G.numRanks) (t : Fin G.tokensPerRank)
    (ch : Fin G.nChunks) (cl : Fin G.nPerChunk) : Addr :=
  ⟨.global dst.val, "symm_reduced_topk",
    (seg.val * G.tokensPerRank + t.val) * G.totalN + (G.flatCol ch cl).val⟩

/-- Local final output cell `moe_out[t, ch * nPerChunk + cl]` on rank `r` (`:631, 675, 946`). -/
def outAddr (r : Fin G.numRanks) (t : Fin G.tokensPerRank)
    (ch : Fin G.nChunks) (cl : Fin G.nPerChunk) : Addr :=
  ⟨.global r.val, "moe_out", t.val * G.totalN + (G.flatCol ch cl).val⟩

theorem symmSigAddr_symm (dst : Fin G.numRanks) (ch : Fin G.nChunks) (seg : Fin G.numRanks) :
    isSymm (G.symmSigAddr dst ch seg).region = true := by
  simp [isSymm, symmSigAddr]

theorem k11Addr_symm (dst src : Fin G.numRanks) :
    isSymm (G.k11Addr dst src).region = true := by
  simp [isSymm, k11Addr]

theorem symmBufAddr_symm (dst seg : Fin G.numRanks) (t : Fin G.tokensPerRank)
    (ch : Fin G.nChunks) (cl : Fin G.nPerChunk) :
    isSymm (G.symmBufAddr dst seg t ch cl).region = true := by
  simp [isSymm, symmBufAddr]

/-- Full injectivity of `gemmAddr` across all 6 coordinates (rank, segment, token, slot, chunk, col). -/
theorem gemmAddr_inj {r₁ r₂ seg₁ seg₂ : Fin G.numRanks} {t₁ t₂ : Fin G.tokensPerRank}
    {s₁ s₂ : Fin G.topk} {ch₁ ch₂ : Fin G.nChunks} {cl₁ cl₂ : Fin G.nPerChunk}
    (h : G.gemmAddr r₁ seg₁ t₁ s₁ ch₁ cl₁ = G.gemmAddr r₂ seg₂ t₂ s₂ ch₂ cl₂) :
    r₁ = r₂ ∧ seg₁ = seg₂ ∧ t₁ = t₂ ∧ s₁ = s₂ ∧ ch₁ = ch₂ ∧ cl₁ = cl₂ := by
  simp only [gemmAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  obtain ⟨hr, hidx⟩ := h
  obtain ⟨hrow, hcol⟩ := mul_add_inj (G.flatCol ch₁ cl₁).isLt (G.flatCol ch₂ cl₂).isLt hidx
  obtain ⟨hch, hcl⟩ := G.flatCol_inj (Fin.ext hcol)
  obtain ⟨htok, hs⟩ := mul_add_inj s₁.isLt s₂.isLt hrow
  obtain ⟨hseg, ht⟩ := mul_add_inj t₁.isLt t₂.isLt htok
  exact ⟨Fin.ext hr, Fin.ext hseg, Fin.ext ht, Fin.ext hs, hch, hcl⟩

theorem cntAddr_inj {r₁ r₂ : Fin G.numRanks} {ch₁ ch₂ : Fin G.nChunks}
    (h : G.cntAddr r₁ ch₁ = G.cntAddr r₂ ch₂) : r₁ = r₂ ∧ ch₁ = ch₂ := by
  simp only [cntAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem flagAddr_inj {r₁ r₂ : Fin G.numRanks} {ch₁ ch₂ : Fin G.nChunks}
    (h : G.flagAddr r₁ ch₁ = G.flagAddr r₂ ch₂) : r₁ = r₂ ∧ ch₁ = ch₂ := by
  simp only [flagAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

/-- Cross-chunk separation for `rs_counter`: distinct `(r, ch, seg)` map to distinct addresses. -/
theorem rsCntAddr_inj {r₁ r₂ seg₁ seg₂ : Fin G.numRanks} {ch₁ ch₂ : Fin G.nChunks}
    (h : G.rsCntAddr r₁ ch₁ seg₁ = G.rsCntAddr r₂ ch₂ seg₂) :
    r₁ = r₂ ∧ ch₁ = ch₂ ∧ seg₁ = seg₂ := by
  simp only [rsCntAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  obtain ⟨hch, hseg⟩ := mul_add_inj seg₁.isLt seg₂.isLt h.2
  exact ⟨Fin.ext h.1, Fin.ext hch, Fin.ext hseg⟩

/-- Cross-chunk separation for `symm_barrier`: distinct `(dst, ch, seg)` map to distinct slots. -/
theorem symmSigAddr_inj {d₁ d₂ seg₁ seg₂ : Fin G.numRanks} {ch₁ ch₂ : Fin G.nChunks}
    (h : G.symmSigAddr d₁ ch₁ seg₁ = G.symmSigAddr d₂ ch₂ seg₂) :
    d₁ = d₂ ∧ ch₁ = ch₂ ∧ seg₁ = seg₂ := by
  simp only [symmSigAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  obtain ⟨hch, hseg⟩ := mul_add_inj seg₁.isLt seg₂.isLt h.2
  exact ⟨Fin.ext h.1, Fin.ext hch, Fin.ext hseg⟩

theorem k11Addr_inj {d₁ d₂ s₁ s₂ : Fin G.numRanks}
    (h : G.k11Addr d₁ s₁ = G.k11Addr d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [k11Addr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

/-- Cross-chunk & multi-token separation for `symm_reduced_topk`. -/
theorem symmBufAddr_inj {d₁ d₂ seg₁ seg₂ : Fin G.numRanks} {t₁ t₂ : Fin G.tokensPerRank}
    {ch₁ ch₂ : Fin G.nChunks} {cl₁ cl₂ : Fin G.nPerChunk}
    (h : G.symmBufAddr d₁ seg₁ t₁ ch₁ cl₁ = G.symmBufAddr d₂ seg₂ t₂ ch₂ cl₂) :
    d₁ = d₂ ∧ seg₁ = seg₂ ∧ t₁ = t₂ ∧ ch₁ = ch₂ ∧ cl₁ = cl₂ := by
  simp only [symmBufAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  obtain ⟨htok, hcol⟩ := mul_add_inj (G.flatCol ch₁ cl₁).isLt (G.flatCol ch₂ cl₂).isLt h.2
  obtain ⟨hch, hcl⟩ := G.flatCol_inj (Fin.ext hcol)
  obtain ⟨hseg, ht⟩ := mul_add_inj t₁.isLt t₂.isLt htok
  exact ⟨Fin.ext h.1, Fin.ext hseg, Fin.ext ht, hch, hcl⟩

/-- Cross-chunk & multi-token separation for `moe_out`. -/
theorem outAddr_inj {r₁ r₂ : Fin G.numRanks} {t₁ t₂ : Fin G.tokensPerRank}
    {ch₁ ch₂ : Fin G.nChunks} {cl₁ cl₂ : Fin G.nPerChunk}
    (h : G.outAddr r₁ t₁ ch₁ cl₁ = G.outAddr r₂ t₂ ch₂ cl₂) :
    r₁ = r₂ ∧ t₁ = t₂ ∧ ch₁ = ch₂ ∧ cl₁ = cl₂ := by
  simp only [outAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  obtain ⟨ht, hcol⟩ := mul_add_inj (G.flatCol ch₁ cl₁).isLt (G.flatCol ch₂ cl₂).isLt h.2
  obtain ⟨hch, hcl⟩ := G.flatCol_inj (Fin.ext hcol)
  exact ⟨Fin.ext h.1, Fin.ext ht, hch, hcl⟩

/-- All D4 cells (covering both ring and A2A address families). -/
def IsD4GeomCell (p : Addr) : Prop :=
  (∃ r seg t s ch cl, p = G.gemmAddr r seg t s ch cl) ∨
  (∃ r ch, p = G.cntAddr r ch) ∨
  (∃ r ch, p = G.flagAddr r ch) ∨
  (∃ r ch seg, p = G.rsCntAddr r ch seg) ∨
  (∃ d ch seg, p = G.symmSigAddr d ch seg) ∨
  (∃ d src, p = G.k11Addr d src) ∨
  (∃ d seg t ch cl, p = G.symmBufAddr d seg t ch cl) ∨
  (∃ r t ch cl, p = G.outAddr r t ch cl)

/-! ## General-Geometry Reference Bridge & Multi-Rank BF16 Exactness -/

/-- Convert `(r, seg, t, slot, ch, cl)` inputs into `Reference.output`'s flat-token/flat-column shape. -/
def toRefRows (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
    Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ) :
    Fin G.numRanks → Fin (G.numRanks * G.tokensPerRank) → Fin G.topk → Fin G.totalN → ℝ :=
  fun r tok slot col =>
    let st := finProdFinEquiv.symm tok
    vals r st.1 st.2 slot (G.colChunk col) (G.colLocal col)

/-- On any covering rank order (`ringReduceOrder` or `a2aReduceOrder`), `Reference.output`
at `(dst, t, flatCol ch cl)` equals the exact double sum over ranks and expert slots. -/
theorem refOutput_eq_sum
    (order : Fin G.numRanks → Fin G.tokensPerRank × Fin G.totalN → ReduceOrder (Fin G.numRanks))
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (dst : Fin G.numRanks) (t : Fin G.tokensPerRank)
    (ch : Fin G.nChunks) (cl : Fin G.nPerChunk)
    (hcov : (order dst (t, G.flatCol ch cl)).Covers) :
    Reference.output order (G.toRefRows vals) dst (t, G.flatCol ch cl) =
      ∑ q : Fin G.numRanks, ∑ k : Fin G.topk, vals q dst t k ch cl := by
  rw [Reference.output_of_covers _ _ dst t (G.flatCol ch cl) hcov]
  refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun k _ => ?_
  simp [toRefRows, G.colChunk_flatCol, G.colLocal_flatCol]

/-- Ring partial sum of per-rank top-k sums at the final round equals `Reference.output`
under `ringReduceOrder`. -/
theorem ringPartialSum_eq_refOutput
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (dst : Fin G.numRanks) (t : Fin G.tokensPerRank)
    (ch : Fin G.nChunks) (cl : Fin G.nPerChunk) :
    G.ringPartialSum (fun q => ∑ k : Fin G.topk, vals q dst t k ch cl) dst (G.numRanks - 1) =
      Reference.output (fun r _ => G.ringReduceOrder r) (G.toRefRows vals) dst (t, G.flatCol ch cl) := by
  rw [G.ringPartialSum_last,
    ReduceOrder.eval_eq_sum_of_covers _ (G.ringReduceOrder_covers dst),
    G.refOutput_eq_sum _ _ dst t ch cl (G.ringReduceOrder_covers dst)]

/-- Multi-chunk non-interference at the specification level: modifying inputs in chunks
`ch' ≠ ch` leaves `Reference.output` at chunk `ch` unchanged. -/
theorem refOutput_chunk_noninterference
    (order : Fin G.numRanks → Fin G.tokensPerRank × Fin G.totalN → ReduceOrder (Fin G.numRanks))
    (vals₁ vals₂ : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (dst : Fin G.numRanks) (t : Fin G.tokensPerRank)
    (ch : Fin G.nChunks) (cl : Fin G.nPerChunk)
    (hcov : (order dst (t, G.flatCol ch cl)).Covers)
    (hagree : ∀ q k, vals₁ q dst t k ch cl = vals₂ q dst t k ch cl) :
    Reference.output order (G.toRefRows vals₁) dst (t, G.flatCol ch cl) =
      Reference.output order (G.toRefRows vals₂) dst (t, G.flatCol ch cl) := by
  rw [G.refOutput_eq_sum order vals₁ dst t ch cl hcov,
      G.refOutput_eq_sum order vals₂ dst t ch cl hcov]
  exact Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun k _ => hagree q k

private theorem foldl_add_rat {ι : Type} (f : ι → Rat) (xs : List ι) (acc : Rat) :
    xs.foldl (fun a i => a + f i) acc = acc + (xs.map f).sum := by
  induction xs generalizing acc with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih]
    ring

private theorem foldValues_eq_list_sum {ι : Type} (f : ι → Rat) (xs : List ι) :
    VeriTile.Tests.T05Pilot.foldValues f xs = (xs.map f).sum := by
  cases xs with
  | nil => rfl
  | cons x rest =>
    simp [VeriTile.Tests.T05Pilot.foldValues, foldl_add_rat]

/-- Multi-rank, multi-slot software BF16 exactness along any covering rank list
`rankList` (e.g., `ringReduceOrder` for arbitrary `numRanks ≥ 2`) when every local
2-slot sum and every cross-rank running prefix sum is BF16-representable. -/
theorem exact_bf16_general_ranks
    (rankList : List (Fin G.numRanks))
    (hnd : rankList.Nodup)
    (hfull : ∀ q : Fin G.numRanks, q ∈ rankList)
    (values : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin 2 → Fin G.nChunks → Fin G.nPerChunk → Rat)
    (dst : Fin G.numRanks) (t : Fin G.tokensPerRank)
    (ch : Fin G.nChunks) (cl : Fin G.nPerChunk)
    (words : Fin G.numRanks → Fin 2 → T05.BF16.Word)
    (hfin : ∀ q j, (words q j).toRat? = some (values q dst t j ch cl))
    (hlocal : ∀ q, T05.BF16.Representable (values q dst t 0 ch cl + values q dst t 1 ch cl))
    (horder : T05.BF16.ExactOrder (rankList.map fun q =>
      values q dst t 0 ch cl + values q dst t 1 ch cl)) :
    let subtotalWord := fun q => FP.add .ieeeValue (words q 0) (words q 1)
    ∃ z : Rat,
      (T05.BF16.addWords (rankList.map subtotalWord)).toRat? = some z ∧
      (z : ℝ) = ∑ q : Fin G.numRanks, ∑ k : Fin 2, (values q dst t k ch cl : ℝ) := by
  intro subtotalWord
  let subtotalVal := fun q => values q dst t 0 ch cl + values q dst t 1 ch cl
  have hsubFin : ∀ q : Fin G.numRanks, (subtotalWord q).toRat? = some (subtotalVal q) := by
    intro q
    let w : Bool → T05.BF16.Word := fun b => if b then words q 1 else words q 0
    let v : Bool → Rat := fun b => if b then values q dst t 1 ch cl else values q dst t 0 ch cl
    have hf : ∀ b : Bool, (w b).toRat? = some (v b) := by
      intro b; cases b <;> exact hfin q _
    have hok : T05.BF16.ExactOrder ([false, true].map v) := ⟨hlocal q, trivial⟩
    exact T05.BF16.words_exact w v [false, true] hf hok
  have hex := T05.BF16.words_exact subtotalWord subtotalVal rankList hsubFin horder
  rw [foldValues_eq_list_sum] at hex
  refine ⟨(rankList.map subtotalVal).sum, hex, ?_⟩
  have htoFinset : rankList.toFinset = Finset.univ := by
    ext q; simp [hfull q]
  have hsumRat : (rankList.map subtotalVal).sum = ∑ q : Fin G.numRanks, subtotalVal q := by
    rw [← htoFinset, List.sum_toFinset subtotalVal hnd]
  rw [hsumRat]
  push_cast
  refine Finset.sum_congr rfl fun q _ => ?_
  simp [subtotalVal, Fin.sum_univ_two]

/-! ## Segment Infrastructure (Reusable Across Ring, A2A, and Negatives) -/

/-- Helper: memory-only update to global cells is realizable by `σ.setView (.cta c)`. -/
theorem globalUpdate_eq_setView (c : Cta) (σ σ' : DistState)
    (hRanks : σ'.numRanks = σ.numRanks)
    (hCtx : σ'.context = σ.context)
    (hNonVis : ∀ p, ¬ ViewName.Visible (.cta c) p → σ'.cell p = σ.cell p) :
    ∃ b, σ' = σ.setView (.cta c) b := by
  let b : BlockState := { σ.view (.cta c) with mem := fun name i => σ'.cell (ViewName.address (.cta c) name i) }
  refine ⟨b, ?_⟩
  have h1 : (σ.setView (.cta c) b).numRanks = σ.numRanks := rfl
  have h2 : (σ.setView (.cta c) b).cell = σ'.cell := by
    funext p
    by_cases hv : ViewName.Visible (.cta c) p
    · have hsub := σ.subView_mem_after_write (w := .cta c) (r := .cta c) (cw := c) (cr := c) rfl rfl b p hv hv
      rw [(σ.setSubView (.cta c) b).subView_mem_visible (a := .cta c) (c := c) rfl p hv] at hsub
      change (σ.setSubView (.cta c) b).cell p = σ'.cell p
      rw [hsub]
      simp only [b, ViewName.address_name]
    · change (σ.setSubView (.cta c) b).cell p = σ'.cell p
      rw [σ.cell_setSubView_of_not_visible (.cta c) b p hv, hNonVis p hv]
  have h3 : (σ.setView (.cta c) b).context = σ.context := by
    funext t
    by_cases ht : t = .cta c
    · subst ht
      change (σ.setSubView (.cta c) b).context (.cta c) = σ.context (.cta c)
      have hself := congrArg (fun s : DistState => s.context (.cta c)) (σ.setSubView_subView (.cta c))
      exact hself
    · exact σ.context_setSubView_ne ht b
  cases σ; cases σ'; dsimp only at hRanks hCtx h1 h2 h3
  subst hRanks; subst hCtx
  congr 1; exact h2.symm; exact h3.symm

/-- Build a `FootprintSound` global-memory functional segment for a CTA agent `c`:
updates `σ.cell` via a pure function `upd σ` on the decidable write mask `memW` (all global)
whose values on `{p | memW p = true}` depend only on `σ.cell` restricted to `R`. -/
noncomputable def mkGlobalSeg (c : Cta) (R : Set Addr) (memW : Addr → Bool)
    (upd : DistState → Addr → MemCell) : Segment where
  agent := .cta c
  run σ := some { σ with cell := fun p => if memW p then upd σ p else σ.cell p }
  reads _ := R
  writes _ := {p | memW p = true}

theorem mkGlobalSeg_footprintSound (c : Cta) (R : Set Addr) (memW : Addr → Bool)
    (upd : DistState → Addr → MemCell)
    (hGlobal : ∀ p, memW p = true → ∃ rk, p.space = .global rk)
    (hDet : ∀ σ₁ σ₂, (∀ p ∈ R, σ₁.cell p = σ₂.cell p) → ∀ p, memW p = true → upd σ₁ p = upd σ₂ p) :
    (mkGlobalSeg c R memW upd).FootprintSound where
  frame σ σ' h := by
    cases h
    intro p hp
    have hf : memW p = false := Bool.eq_false_iff.mpr hp
    simp [hf]
  confined σ σ' h := by
    cases h
    refine ⟨globalUpdate_eq_setView c σ _ rfl rfl (fun p hnv => ?_),
      fun a _ _ => by unfold DistState.SameLocal; cases a <;> rfl⟩
    dsimp only
    cases hm : memW p with
    | false => simp
    | true =>
      obtain ⟨rk, hrk⟩ := hGlobal p hm
      have hvis : ViewName.Visible (.cta c) p := by
        cases p with
        | mk sp reg idx =>
          simp only at hrk; subst hrk
          exact ViewName.visible_global (.cta c) rk reg idx
      exact (hnv hvis).elim
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨_, rfl, fun p hp => ?_, ?_⟩
    · have hm : memW p = true := hp
      dsimp only
      simp only [hm, ↓reduceIte]
      exact hDet σ₁ σ₂ hag p hm
    · dsimp only [mkGlobalSeg] at hloc ⊢
      have h1 : DistState.SameLocal (.cta c) σ₁
          { σ₁ with cell := fun p => if memW p = true then upd σ₁ p else σ₁.cell p } := rfl
      have h2 : DistState.SameLocal (.cta c) σ₂
          { σ₂ with cell := fun p => if memW p = true then upd σ₂ p else σ₂.cell p } := rfl
      unfold DistState.SameLocal at hloc h1 h2 ⊢
      rw [← h1, ← h2, ← hloc]

/-- No-op segment for emission-only stages. -/
noncomputable def idleSeg (c : Cta) : Segment :=
  mkGlobalSeg c ∅ (fun _ => false) (fun σ p => σ.cell p)

theorem idleSeg_footprintSound (c : Cta) : (idleSeg c).FootprintSound :=
  mkGlobalSeg_footprintSound c ∅ (fun _ => false) _ (fun _ h => by cases h) (fun _ _ _ _ h => by cases h)

/-- Helper to extract real value from an FP16 cell (matching `RingConsumerCuts.fp16Val`). -/
noncomputable def fp16Real : MemCell → ℝ
  | .of .fp16 (some x) => x
  | _ => 0

theorem fp16Real_of (x : ℝ) : fp16Real (.of .fp16 (some x)) = x := rfl

end D4Geom

#axiomsClean D4Geom.ringCta_disjoint
#axiomsClean D4Geom.ringCta_covers
#axiomsClean D4Geom.a2aCta_disjoint
#axiomsClean D4Geom.a2aCta_covers
#axiomsClean D4Geom.ringReduceOrder_covers
#axiomsClean D4Geom.a2aReduceOrder_covers
#axiomsClean D4Geom.ringPartialSum_eq_refOutput
#axiomsClean D4Geom.refOutput_chunk_noninterference
#axiomsClean D4Geom.exact_bf16_general_ranks

end VeriTile.Bench.MoeReduceRS.OtherGeom
