import bench.dist.moe.allgather_group_gemm.RoutingSources
import bench.dist.moe.allgather_group_gemm.Proofs.BarrierSite
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D6 Routing Kernels behind `RoutingTables` (#1446, Part 1 + Swizzle Bridge)

Proves Part 1 of ticket #1446 on a hand-written functional model of
`calc_sorted_gather_index_kernel` (`allgather_group_gemm_fixed.py:89-169`, launched at L186) and
builds the bridge from that model + the `SwizzlePerm` contract for the un-vendored
`threadblock_swizzle_ag_moe_kernel` (`triton_dist.kernels.nvidia.threadblock_swizzle_ag_moe_triton`
at pin `7908e4ea`, launched at L238) directly into D6's signed `Consumer.consumer_launch` and
`Consumer.consumer_barrier_launch`:

1. **Order-independent relaxed `atomic_add` model (`calc_sorted_gather_index_kernel`)**:
   - Phase 2 histogram (`runHistPhase`) and Phase 5 scatter (`runScatterPhase`) execute their
     relaxed GPU `tl.atomic_add` increments in **arbitrary** schedules (`schedHist`, `schedScatter`
     — any permutation / nodup enumeration of `Fin M`).
   - `histPhase_order_independent`: for every atomic schedule `schedHist`, the histogram counters
     converge to the exact per-(rank, expert) counts `countBucket`.
   - Pure middle-phase functions (`histTranspose`, `ntokensByExpertFrom`, `ntokensPadByExpertFrom`,
     `ntokensPadByExpertAccFrom`, `ntokensByExpertByRankAccFrom`, `mPadFrom`) compute the
     transpose, inclusive prefix sums, padded counts, and `M_pad` directly from `runHistPhase`'s
     output and feed them into Phase 4 (`padInitBuffer`), Phase 5 (`scatterStep`), and `out.2.1`.
   - `ntilesPad_le_numBlockM`: proves the tight dispatcher grid bound
     `ntilesPad ≤ cdiv M TILE_SIZE_M + NUM_EXPERTS - 1 = numBlockM` (fixed listing 454).
   - `calcSortedGatherIndex_order_independent`: for every `ValidTopkIds`, every stale pre-kernel
     memory, and **every** pair of atomic schedules `(schedHist, schedScatter)`, rewrites the
     histogram-derived middle-phase outputs via `histPhase_order_independent` and proves that
     `runCalcSortedGatherIndex` produces exact `countBucket` counts, `M_pad = ntilesPad * BM`,
     `0xffffffff` (`-1`) padding in every unused tail lane, and a unique slot in expert `e`'s
     padded block for every token `t < M` with `topkIds t = e` — satisfying `SortedGatherTables`.
2. **Quoted-source node-shape checks (`RoutingSources.lean`)**:
   - `histPhase_structure`, `padPhase_structure`, `scatterPhase_structure`: check by `rfl` the
     lowered `Node.loop` / `Node.site` shapes of the quoted phases in `RoutingSources.lean`
     (relaxed GPU `atomic_add` sites in `histPhase` / `scatterPhase` and `__syncthreads()` CTA
     barrier sites in `histPhase` / `padPhase`; `padPhase_structure` checks only
     `[.code stmts, .site barSite]` and the barrier, while the `0xffffffff` store inside `stmts`
     is checked against the Python AST by `check_sources.py`, not by Lean).
3. **Bridge to `RoutingTables` and D6 consumer launches**:
   - `SwizzlePerm`: tile-permutation contract for the un-vendored `threadblock_swizzle_ag_moe_kernel`
     (Part 2 of #1446 once `threadblock_swizzle_ag_moe_triton.py` is vendored).
   - `sortedGatherTables_swizzle_discharges_routingTables` and
     `calcSortedGatherIndex_swizzle_discharges_routingTables`: discharge `RoutingTables` with zero
     extra trust assumptions (`#print_trust_assumptions`: `none`).
   - `routing_to_consumer_launch` and `routing_to_consumer_barrier_launch`: discharge `RoutingTables`
     directly into signed `Consumer.consumer_launch` and `Consumer.consumer_barrier_launch`; the
     stream/host handoff from the routing kernels (L186, L238) into the consumer's starting memory
     `σ₀` (L456) is carried by the explicit premises `hsorted_mem`, `hswiz`, and `hntp`
     (`#print_trust_assumptions`: ONLY A20 `d6_fixed_allgather_gathered`).
   - `atomic_order_independent_consumer_output`: for ANY two atomic schedules `sched₁`, `sched₂`,
     both produce valid `RoutingTables` and identical output cells `expected` across every complete
     run of `consumerLaunch`.
4. **Non-vacuous concrete instance & must-fail negatives**:
   - `demo_two_atomic_orders_distinct_tables_same_output`: `M = 4` (`w = 2, rows = 2, topk = 1`),
     `E = 2`, `BM = 2`, tight `ntilesPad = numBlockM = 3`, non-trivial swizzle `tiled_m = [2, 0, 1]`,
     and two distinct atomic schedules yielding **provably distinct** `sorted_token_ids` arrays
     that BOTH satisfy `RoutingTables` and write the **exact same** output `[2, 3, 4, 10]`.
   - `empty_hist_schedule_breaks_output`: shows `runCalcSortedGatherIndex` genuinely depends on
     `schedHist` (an empty histogram schedule changes `M_pad` and `sorted_pad_gather_index` and
     violates `RoutingTables`).
   - `omit_padding_fails_routingTables`, `duplicate_slot_fails_routingTables`, and
     `unswizzled_experts_fails_routingTables`: must-fail negative theorems showing each invariant
     failure violates `RoutingTables`.

### Boundaries
1. **Hand-written functional model**: the proofs are about the hand-written fold
   `runCalcSortedGatherIndex`; the quoted `Body`s in `RoutingSources.lean` are linked to it only
   by `check_sources.py` AST comparison and the `*_structure` node-shape theorems (there is no
   Lean semantic theorem connecting the quoted `Body`s to `runCalcSortedGatherIndex`).
2. **Prefix phase (L130–145)**: `prefixTwoByTwo` quotes the two-rank, two-expert case.
   The counter reset at L147 remains outside the quotation. The model supplies
   `fun _ _ => 0` as the initial value of `runScatterPhase`.
3. **Specialized setup quotation**: `setupZeroTwoByTwo` is quoted only at `TP_SIZE = NUM_EXPERTS = 2`.
4. **Natural-number arithmetic**: counts, prefix sums, and offsets in the model are in `Nat`, not
   two's-complement `int32` (overflow is outside the model).
5. **Phase-internal and cross-phase abstractions**: each `scatterStep` fuses a lane's `atomic_add`
   with its scatter `tl.store` (no interleaving of a lane's store with other lanes' steps); the
   middle-phase values flow functionally into `scatterStep` rather than through memory loads for
   L130–145 / L158–162; and cross-phase `__syncthreads()` ordering is not modelled. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Routing
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.T04.Proofs.QuantFinalMemory

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## Section 1: Geometry and bucket arithmetic -/

/-- Ceiling division `(a + b - 1) / b` (`tl.cdiv`, fixed listing 109, 137, 454). -/
def cdiv (a b : Nat) : Nat := (a + b - 1) / b

theorem cdiv_zero_left {b : Nat} (hb : 0 < b) : cdiv 0 b = 0 := by
  unfold cdiv
  exact Nat.div_eq_of_lt (by omega)

theorem le_cdiv_mul (a : Nat) {b : Nat} (hb : 0 < b) : a ≤ cdiv a b * b := by
  unfold cdiv
  have hmod := Nat.div_add_mod (a + b - 1) b
  have hlt := Nat.mod_lt (a + b - 1) hb
  rw [Nat.mul_comm] at hmod
  omega

theorem cdiv_mul_le (a b : Nat) : cdiv a b * b ≤ a + b - 1 := by
  unfold cdiv
  exact Nat.div_mul_le_self (a + b - 1) b

/-- Geometry of `calc_sorted_gather_index_kernel` and `sort_topk_ids_align_block_size`
(`allgather_group_gemm_fixed.py:96-107, 452-454`). -/
structure RoutingConfig where
  tpSize : Nat
  rows : Nat
  topk : Nat
  numExperts : Nat
  tileSizeM : Nat
  posTp : 0 < tpSize
  posRows : 0 < rows
  posTopk : 0 < topk
  posExperts : 0 < numExperts
  posTile : 0 < tileSizeM

namespace RoutingConfig

/-- Total tokens across all ranks (`ntokens = TP_SIZE * rows`, fixed listing 105). -/
def ntokens (cfg : RoutingConfig) : Nat := cfg.tpSize * cfg.rows

/-- Token-expert slots per rank (`M_per_rank = ntokens_per_rank * TOPK`, fixed listing 106). -/
def mPerRank (cfg : RoutingConfig) : Nat := cfg.rows * cfg.topk

/-- Total output slots (`M = ntokens * TOPK`, fixed listing 107, 452). -/
def M (cfg : RoutingConfig) : Nat := cfg.tpSize * cfg.rows * cfg.topk

/-- Dispatcher's M-dimension CTA grid count (`tl.cdiv(M, BLOCK_SIZE_M) + num_experts - 1`,
fixed listing 454). -/
def numBlockM (cfg : RoutingConfig) : Nat := cdiv cfg.M cfg.tileSizeM + cfg.numExperts - 1

/-- Owning rank of slot `t` (`rank = off // M_per_rank`, fixed listing 126, 157). -/
def rankOf (cfg : RoutingConfig) (t : Nat) : Nat := t / cfg.mPerRank

theorem posMPerRank (cfg : RoutingConfig) : 0 < cfg.mPerRank :=
  Nat.mul_pos cfg.posRows cfg.posTopk

theorem M_eq_tp_mul_mPerRank (cfg : RoutingConfig) : cfg.M = cfg.tpSize * cfg.mPerRank := by
  unfold M mPerRank
  exact Nat.mul_assoc cfg.tpSize cfg.rows cfg.topk

theorem rankOf_lt (cfg : RoutingConfig) {t : Nat} (ht : t < cfg.M) : cfg.rankOf t < cfg.tpSize := by
  unfold rankOf
  rw [Nat.div_lt_iff_lt_mul cfg.posMPerRank, ← cfg.M_eq_tp_mul_mPerRank]
  exact ht

/-- Convert a `RoutingConfig` plus `K` and `bk` into the D6 consumer `Shape`. -/
def toShape (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk) : Shape where
  w := cfg.tpSize
  rows := cfg.rows
  K := K
  topk := cfg.topk
  bk := bk
  posTopk := cfg.posTopk
  posBk := posBk

theorem toShape_M (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk) :
    (cfg.toShape K bk posBk).M = cfg.M := rfl

end RoutingConfig

/-- Every slot `t < M` in `full_topk_ids` selects an in-range expert `0 ≤ topkIds t < numExperts`. -/
def ValidTopkIds (cfg : RoutingConfig) (topkIds : Nat → Nat) : Prop :=
  ∀ t < cfg.M, topkIds t < cfg.numExperts

/-! ## Section 2: Counts, prefix sums, padded offsets, and tile-to-expert map -/

/-- Exact token count in bucket `(rank = r, expert = e)`. -/
def countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat) (r e : Nat) : Nat :=
  ((Finset.univ : Finset (Fin cfg.M)).filter (fun t => cfg.rankOf t.val = r ∧ topkIds t.val = e)).card

/-- Exact token count for expert `e` across all ranks (`ntokens_by_expert[e]`, fixed listing 136). -/
def countExpert (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) : Nat :=
  ((Finset.univ : Finset (Fin cfg.M)).filter (fun t => topkIds t.val = e)).card

/-- Padded tile count for expert `e` (`tl.cdiv(ntokens_by_expert[e], TILE_SIZE_M)`, L137). -/
def padTilesExpert (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) : Nat :=
  cdiv (countExpert cfg topkIds e) cfg.tileSizeM

/-- Padded slot count for expert `e` (`ntokens_pad_by_expert[e]`, fixed listing 137). -/
def padCountExpert (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) : Nat :=
  padTilesExpert cfg topkIds e * cfg.tileSizeM

/-- Exclusive tile offset of expert `e`. -/
def expertTileStart (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) : Nat :=
  ∑ e' ∈ Finset.range e, padTilesExpert cfg topkIds e'

/-- Exclusive padded slot offset of expert `e` (`off_by_expert_pad`, fixed listing 158–159). -/
def expertPadStart (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) : Nat :=
  ∑ e' ∈ Finset.range e, padCountExpert cfg topkIds e'

/-- Exclusive rank-within-expert offset (`off_in_expert_by_rank`, fixed listing 160–162). -/
def rankStart (cfg : RoutingConfig) (topkIds : Nat → Nat) (e r : Nat) : Nat :=
  ∑ r' ∈ Finset.range r, countBucket cfg topkIds r' e

/-- Inclusive expert padded prefix sum (`ntokens_pad_by_expert_acc`, fixed listing 138, 142). -/
def ntokensPadByExpertAcc (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) : Nat :=
  ∑ e' ∈ Finset.range (e + 1), padCountExpert cfg topkIds e'

/-- Inclusive rank-within-expert prefix sum (`ntokens_by_expert_by_rank_acc`, fixed listing 135, 143). -/
def ntokensByExpertByRankAcc (cfg : RoutingConfig) (topkIds : Nat → Nat) (e r : Nat) : Nat :=
  ∑ r' ∈ Finset.range (r + 1), countBucket cfg topkIds r' e

/-- Total padded tiles across all experts (`ntiles_pad`, fixed listing 245, 560). -/
def ntilesPad (cfg : RoutingConfig) (topkIds : Nat → Nat) : Nat :=
  ∑ e ∈ Finset.range cfg.numExperts, padTilesExpert cfg topkIds e

/-- Total padded slots across all experts (`M_pad`, fixed listing 139–140). -/
def mPad (cfg : RoutingConfig) (topkIds : Nat → Nat) : Nat :=
  ∑ e ∈ Finset.range cfg.numExperts, padCountExpert cfg topkIds e

theorem expertPadStart_eq (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    expertPadStart cfg topkIds e = expertTileStart cfg topkIds e * cfg.tileSizeM := by
  unfold expertPadStart expertTileStart padCountExpert
  rw [Finset.sum_mul]

theorem mPad_eq (cfg : RoutingConfig) (topkIds : Nat → Nat) :
    mPad cfg topkIds = ntilesPad cfg topkIds * cfg.tileSizeM := by
  unfold mPad ntilesPad padCountExpert
  rw [Finset.sum_mul]

theorem expertPadStart_eq_acc (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    (if e = 0 then 0 else ntokensPadByExpertAcc cfg topkIds (e - 1)) =
      expertPadStart cfg topkIds e := by
  cases e with
  | zero => simp [expertPadStart]
  | succ k => simp [ntokensPadByExpertAcc, expertPadStart]

theorem rankStart_eq_acc (cfg : RoutingConfig) (topkIds : Nat → Nat) (e r : Nat) :
    (if r = 0 then 0 else ntokensByExpertByRankAcc cfg topkIds e (r - 1)) =
      rankStart cfg topkIds e r := by
  cases r with
  | zero => simp [rankStart]
  | succ k => simp [ntokensByExpertByRankAcc, rankStart]

theorem sum_countBucket_eq_countExpert (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    ∑ r ∈ Finset.range cfg.tpSize, countBucket cfg topkIds r e = countExpert cfg topkIds e := by
  unfold countBucket countExpert
  rw [← Finset.card_biUnion]
  · congr 1
    ext t
    simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨_, _, _, ht⟩; exact ht
    · intro ht; exact ⟨cfg.rankOf t.val, cfg.rankOf_lt t.isLt, rfl, ht⟩
  · intro r₁ _ r₂ _ hne
    show Disjoint _ _
    rw [Finset.disjoint_left]
    intro t ht₁ ht₂
    simp only [Finset.mem_filter] at ht₁ ht₂
    exact hne (ht₁.2.1.symm.trans ht₂.2.1)

theorem sum_countExpert_eq_M (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (hvalid : ValidTopkIds cfg topkIds) :
    ∑ e ∈ Finset.range cfg.numExperts, countExpert cfg topkIds e = cfg.M := by
  unfold countExpert
  rw [← Finset.card_biUnion]
  · have huniv : (Finset.range cfg.numExperts).biUnion
        (fun e => (Finset.univ : Finset (Fin cfg.M)).filter (fun t => topkIds t.val = e)) =
        Finset.univ := by
      ext t
      simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_filter, Finset.mem_univ,
        true_and, iff_true]
      exact ⟨topkIds t.val, hvalid t.val t.isLt, rfl⟩
    rw [huniv, Finset.card_univ, Fintype.card_fin]
  · intro e₁ _ e₂ _ hne
    show Disjoint _ _
    rw [Finset.disjoint_left]
    intro t ht₁ ht₂
    simp only [Finset.mem_filter] at ht₁ ht₂
    exact hne (ht₁.2.symm.trans ht₂.2)

/-- **Tight grid-size theorem**: the total padded tile count produced by
`calc_sorted_gather_index_kernel` never exceeds the fixed dispatcher's
`num_block_m = cdiv(M, BLOCK_SIZE_M) + num_experts - 1` (fixed listing 454). -/
theorem ntilesPad_le_numBlockM (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (hvalid : ValidTopkIds cfg topkIds) :
    ntilesPad cfg topkIds ≤ cfg.numBlockM := by
  have hBM := cfg.posTile
  have hE := cfg.posExperts
  have hsum_le : mPad cfg topkIds ≤
      ∑ e ∈ Finset.range cfg.numExperts, (countExpert cfg topkIds e + cfg.tileSizeM - 1) := by
    unfold mPad padCountExpert padTilesExpert
    exact Finset.sum_le_sum fun e _ => cdiv_mul_le (countExpert cfg topkIds e) cfg.tileSizeM
  have hsum_eq : ∑ e ∈ Finset.range cfg.numExperts, (countExpert cfg topkIds e + cfg.tileSizeM - 1) =
      cfg.M + cfg.numExperts * (cfg.tileSizeM - 1) := by
    have hsplit : ∀ e, countExpert cfg topkIds e + cfg.tileSizeM - 1 =
        countExpert cfg topkIds e + (cfg.tileSizeM - 1) := fun _ => by omega
    simp_rw [hsplit, Finset.sum_add_distrib, sum_countExpert_eq_M cfg topkIds hvalid,
      Finset.sum_const, Finset.card_range, smul_eq_mul]
  rw [hsum_eq, mPad_eq] at hsum_le
  have hMle := le_cdiv_mul cfg.M hBM
  have hmul : cfg.numExperts * (cfg.tileSizeM - 1) + cfg.numExperts =
      cfg.numExperts * cfg.tileSizeM := by
    calc cfg.numExperts * (cfg.tileSizeM - 1) + cfg.numExperts
        = cfg.numExperts * (cfg.tileSizeM - 1) + cfg.numExperts * 1 := by ring
      _ = cfg.numExperts * (cfg.tileSizeM - 1 + 1) := by rw [← Nat.mul_add]
      _ = cfg.numExperts * cfg.tileSizeM := by rw [Nat.sub_add_cancel hBM]
  have hlt : ntilesPad cfg topkIds * cfg.tileSizeM <
      (cdiv cfg.M cfg.tileSizeM + cfg.numExperts) * cfg.tileSizeM := by
    rw [Nat.add_mul]
    omega
  have hlt' : ntilesPad cfg topkIds < cdiv cfg.M cfg.tileSizeM + cfg.numExperts :=
    Nat.lt_of_mul_lt_mul_right hlt
  unfold RoutingConfig.numBlockM
  omega

theorem expertTileStart_succ (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    expertTileStart cfg topkIds (e + 1) =
      expertTileStart cfg topkIds e + padTilesExpert cfg topkIds e := by
  unfold expertTileStart
  exact Finset.sum_range_succ _ e

theorem expertTileStart_mono (cfg : RoutingConfig) (topkIds : Nat → Nat) {e₁ e₂ : Nat}
    (hle : e₁ ≤ e₂) : expertTileStart cfg topkIds e₁ ≤ expertTileStart cfg topkIds e₂ := by
  unfold expertTileStart
  exact Finset.sum_le_sum_of_subset (Finset.range_mono hle)

theorem expertPadStart_succ (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    expertPadStart cfg topkIds (e + 1) =
      expertPadStart cfg topkIds e + padCountExpert cfg topkIds e := by
  unfold expertPadStart
  exact Finset.sum_range_succ _ e

theorem expertPadStart_mono (cfg : RoutingConfig) (topkIds : Nat → Nat) {e₁ e₂ : Nat}
    (hle : e₁ ≤ e₂) : expertPadStart cfg topkIds e₁ ≤ expertPadStart cfg topkIds e₂ := by
  unfold expertPadStart
  exact Finset.sum_le_sum_of_subset (Finset.range_mono hle)

theorem rankStart_succ (cfg : RoutingConfig) (topkIds : Nat → Nat) (e r : Nat) :
    rankStart cfg topkIds e (r + 1) = rankStart cfg topkIds e r + countBucket cfg topkIds r e := by
  unfold rankStart
  exact Finset.sum_range_succ _ r

theorem rankStart_mono (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) {r₁ r₂ : Nat}
    (hle : r₁ ≤ r₂) : rankStart cfg topkIds e r₁ ≤ rankStart cfg topkIds e r₂ := by
  unfold rankStart
  exact Finset.sum_le_sum_of_subset (Finset.range_mono hle)

theorem rankStart_tpSize (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    rankStart cfg topkIds e cfg.tpSize = countExpert cfg topkIds e :=
  sum_countBucket_eq_countExpert cfg topkIds e

theorem rankStart_add_count_le (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat)
    {r : Nat} (hr : r < cfg.tpSize) :
    rankStart cfg topkIds e r + countBucket cfg topkIds r e ≤ countExpert cfg topkIds e := by
  rw [← rankStart_succ, ← rankStart_tpSize cfg topkIds e]
  exact rankStart_mono cfg topkIds e hr

theorem countExpert_le_padCountExpert (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    countExpert cfg topkIds e ≤ padCountExpert cfg topkIds e :=
  le_cdiv_mul (countExpert cfg topkIds e) cfg.posTile

/-- Every pre-swizzle tile `u < ntilesPad` belongs to a unique expert `e < numExperts` whose
tile interval `[expertTileStart e, expertTileStart (e + 1))` contains `u`. -/
theorem existsUnique_expert_of_tile (cfg : RoutingConfig) (topkIds : Nat → Nat) {u : Nat}
    (hu : u < ntilesPad cfg topkIds) :
    ∃! e, e < cfg.numExperts ∧
      expertTileStart cfg topkIds e ≤ u ∧ u < expertTileStart cfg topkIds (e + 1) := by
  have hex : ∃ e < cfg.numExperts,
      expertTileStart cfg topkIds e ≤ u ∧ u < expertTileStart cfg topkIds (e + 1) := by
    have hrec : ∀ n, u < expertTileStart cfg topkIds n →
        ∃ e < n, expertTileStart cfg topkIds e ≤ u ∧ u < expertTileStart cfg topkIds (e + 1) := by
      intro n
      induction n with
      | zero => simp [expertTileStart]
      | succ k ih =>
        intro hlt
        by_cases hk : u < expertTileStart cfg topkIds k
        · obtain ⟨e, he, hlo, hhi⟩ := ih hk
          exact ⟨e, Nat.lt_succ_of_lt he, hlo, hhi⟩
        · exact ⟨k, Nat.lt_succ_self k, Nat.le_of_not_lt hk, hlt⟩
    exact hrec cfg.numExperts hu
  obtain ⟨e, he, hlo, hhi⟩ := hex
  refine ⟨e, ⟨he, hlo, hhi⟩, fun e' ⟨_, hlo', hhi'⟩ => ?_⟩
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have hmono : expertTileStart cfg topkIds (e' + 1) ≤ expertTileStart cfg topkIds e :=
      expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt hlt)
    omega
  · have hmono : expertTileStart cfg topkIds (e + 1) ≤ expertTileStart cfg topkIds e' :=
      expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt hgt)
    omega

/-- Pre-swizzle expert owner of tile `u` (computable scan over `0 .. numExperts - 1`). -/
def preExpertOfTile (cfg : RoutingConfig) (topkIds : Nat → Nat) (u : Nat) : Nat :=
  ((List.range cfg.numExperts).find? fun e =>
    decide (expertTileStart cfg topkIds e ≤ u ∧ u < expertTileStart cfg topkIds (e + 1))).getD 0

theorem preExpertOfTile_spec (cfg : RoutingConfig) (topkIds : Nat → Nat) {u : Nat}
    (hu : u < ntilesPad cfg topkIds) :
    let e := preExpertOfTile cfg topkIds u
    e < cfg.numExperts ∧
      expertTileStart cfg topkIds e ≤ u ∧ u < expertTileStart cfg topkIds (e + 1) := by
  obtain ⟨e₀, ⟨he₀, hlo₀, hhi₀⟩, huniq⟩ := existsUnique_expert_of_tile cfg topkIds hu
  unfold preExpertOfTile
  cases hfind : (List.range cfg.numExperts).find? (fun e =>
      decide (expertTileStart cfg topkIds e ≤ u ∧ u < expertTileStart cfg topkIds (e + 1))) with
  | none =>
    exfalso
    have hfalse := List.find?_eq_none.mp hfind e₀ (List.mem_range.mpr he₀)
    simp [hlo₀, hhi₀] at hfalse
  | some e =>
    have hmem := List.mem_of_find?_eq_some hfind
    have hpred := List.find?_some hfind
    simp only [List.mem_range, decide_eq_true_eq] at hmem hpred
    exact ⟨hmem, hpred.1, hpred.2⟩

theorem preExpertOfTile_eq_of_mem (cfg : RoutingConfig) (topkIds : Nat → Nat) {u e : Nat}
    (he : e < cfg.numExperts)
    (hlo : expertTileStart cfg topkIds e ≤ u)
    (hhi : u < expertTileStart cfg topkIds (e + 1)) :
    preExpertOfTile cfg topkIds u = e := by
  have hu : u < ntilesPad cfg topkIds :=
    lt_of_lt_of_le hhi (expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt he))
  have hspec := preExpertOfTile_spec cfg topkIds hu
  obtain ⟨_, _, huniq⟩ := existsUnique_expert_of_tile cfg topkIds hu
  exact (huniq _ hspec).trans (huniq e ⟨he, hlo, hhi⟩).symm

/-! ## Section 3: Order-independent relaxed `atomic_add` model for `calc_sorted_gather_index_kernel` -/

/-- The int32 padding sentinel `0xffffffff` written in Phase 4 (`allgather_group_gemm_fixed.py:150`).
In two's-complement int32 it equals `-1` (`VeriTile.Triton.Int32Bits.toInt_negOne`). -/
def padSentinel : Int := Int32Bits.toInt { bits := 0xffffffff#32 }

theorem padSentinel_eq_negOne : padSentinel = -1 := Int32Bits.toInt_negOne

theorem padSentinel_lt_zero : padSentinel < 0 := by
  rw [padSentinel_eq_negOne]; omega

/-- Any execution schedule (interleaving / linearization order) of the `M` active lanes' relaxed
`atomic_add` increments in `calc_sorted_gather_index_kernel`: every token slot `t : Fin M` executes
its atomic increment exactly once, in arbitrary order. -/
def IsAtomicSchedule (M : Nat) (sched : List (Fin M)) : Prop :=
  sched.Nodup ∧ ∀ t : Fin M, t ∈ sched

/-- Every permutation `π : Equiv.Perm (Fin M)` induces an atomic schedule. -/
def scheduleOfPerm {M : Nat} (π : Equiv.Perm (Fin M)) : List (Fin M) :=
  (List.finRange M).map π

theorem scheduleOfPerm_isAtomicSchedule {M : Nat} (π : Equiv.Perm (Fin M)) :
    IsAtomicSchedule M (scheduleOfPerm π) := by
  refine ⟨(List.nodup_finRange M).map π.injective, fun t => ?_⟩
  refine List.mem_map.mpr ⟨π.symm t, List.mem_finRange _, by simp⟩

/-- Per-(rank, expert) histogram table produced by Phase 2 (`ntokens_by_rank_by_expert`). -/
abbrev Hist := Nat → Nat → Nat

/-- One relaxed `atomic_add(..., 1)` step in Phase 2 (`allgather_group_gemm_fixed.py:127`). -/
def histStep (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (counter : Hist) (t : Fin cfg.M) : Hist :=
  fun r e => if r = cfg.rankOf t.val ∧ e = topkIds t.val then counter r e + 1 else counter r e

/-- Phase 1 + Phase 2 (`allgather_group_gemm_fixed.py:120-129`): zero `ntokens_by_rank_by_expert`
then execute the `M` relaxed `atomic_add` increments in schedule order `schedHist`. -/
def runHistPhase (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (schedHist : List (Fin cfg.M)) : Hist :=
  schedHist.foldl (histStep cfg topkIds) (fun _ _ => 0)

private theorem foldl_histStep_eq (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (l : List (Fin cfg.M)) (init : Hist) (r e : Nat) :
    l.foldl (histStep cfg topkIds) init r e =
      init r e + (l.filter (fun t => decide (cfg.rankOf t.val = r ∧ topkIds t.val = e))).length := by
  induction l generalizing init with
  | nil => simp
  | cons a rest ih =>
    simp only [List.foldl_cons, List.filter_cons]
    rw [ih]
    by_cases h : cfg.rankOf a.val = r ∧ topkIds a.val = e
    · have h' : r = cfg.rankOf a.val ∧ e = topkIds a.val := ⟨h.1.symm, h.2.symm⟩
      unfold histStep
      rw [if_pos h', decide_eq_true h, if_pos rfl, List.length_cons]
      omega
    · have h' : ¬ (r = cfg.rankOf a.val ∧ e = topkIds a.val) := fun ⟨h1, h2⟩ => h ⟨h1.symm, h2.symm⟩
      unfold histStep
      rw [if_neg h', decide_eq_false h]
      rfl

/-- **Phase 2 atomic-order-independence**: for ANY atomic schedule `schedHist`, the relaxed
`atomic_add` histogram computes the exact per-(rank, expert) counts `countBucket`. -/
theorem histPhase_order_independent (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (schedHist : List (Fin cfg.M)) (hsched : IsAtomicSchedule cfg.M schedHist) (r e : Nat) :
    runHistPhase cfg topkIds schedHist r e = countBucket cfg topkIds r e := by
  unfold runHistPhase countBucket
  rw [foldl_histStep_eq, Nat.zero_add]
  have hnodup : (schedHist.filter (fun t => decide (cfg.rankOf t.val = r ∧ topkIds t.val = e))).Nodup :=
    hsched.1.filter _
  rw [← List.toFinset_card_of_nodup hnodup]
  congr 1
  ext t
  constructor
  · intro ht
    have h1 := (List.mem_filter.mp (List.mem_toFinset.mp ht)).2
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, of_decide_eq_true h1⟩
  · intro ht
    have h1 := (Finset.mem_filter.mp ht).2
    exact List.mem_toFinset.mpr (List.mem_filter.mpr ⟨hsched.2 t, decide_eq_true h1⟩)

/-! ### Phase 3 (L130–145): pure middle-phase functions of the Phase 2 histogram `hist` -/

/-- Transpose `ntokens_by_expert_by_rank = ntokens_by_rank_by_expert.T` (fixed listing 133). -/
def histTranspose (hist : Hist) (e r : Nat) : Nat := hist r e

/-- Per-expert count `ntokens_by_expert = tl.sum(ntokens_by_expert_by_rank, axis=1)`
computed from histogram `hist` (fixed listing 136). -/
def ntokensByExpertFrom (cfg : RoutingConfig) (hist : Hist) (e : Nat) : Nat :=
  ∑ r ∈ Finset.range cfg.tpSize, histTranspose hist e r

/-- Per-expert padded slot count `ntokens_pad_by_expert = tl.cdiv(ntokens_by_expert, TILE_SIZE_M) * TILE_SIZE_M`
computed from histogram `hist` (fixed listing 137). -/
def ntokensPadByExpertFrom (cfg : RoutingConfig) (hist : Hist) (e : Nat) : Nat :=
  cdiv (ntokensByExpertFrom cfg hist e) cfg.tileSizeM * cfg.tileSizeM

/-- Inclusive expert padded prefix sum `ntokens_pad_by_expert_acc = tl.cumsum(ntokens_pad_by_expert, axis=0)`
computed from histogram `hist` (fixed listing 138, 142). -/
def ntokensPadByExpertAccFrom (cfg : RoutingConfig) (hist : Hist) (e : Nat) : Nat :=
  ∑ e' ∈ Finset.range (e + 1), ntokensPadByExpertFrom cfg hist e'

/-- Inclusive rank-within-expert prefix sum `ntokens_by_expert_by_rank_acc = tl.cumsum(ntokens_by_expert_by_rank, axis=1)`
computed from histogram `hist` (fixed listing 135, 143). -/
def ntokensByExpertByRankAccFrom (hist : Hist) (e r : Nat) : Nat :=
  ∑ r' ∈ Finset.range (r + 1), histTranspose hist e r'

/-- Total padded slots `M_pad = tl.sum(ntokens_pad_by_expert)` computed from histogram `hist`
(fixed listing 139–140). -/
def mPadFrom (cfg : RoutingConfig) (hist : Hist) : Nat :=
  ∑ e ∈ Finset.range cfg.numExperts, ntokensPadByExpertFrom cfg hist e

theorem ntokensByExpertFrom_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    ntokensByExpertFrom cfg (countBucket cfg topkIds) e = countExpert cfg topkIds e :=
  sum_countBucket_eq_countExpert cfg topkIds e

theorem ntokensPadByExpertFrom_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    ntokensPadByExpertFrom cfg (countBucket cfg topkIds) e = padCountExpert cfg topkIds e := by
  unfold ntokensPadByExpertFrom padCountExpert padTilesExpert
  rw [ntokensByExpertFrom_countBucket]

theorem ntokensPadByExpertAccFrom_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat) :
    ntokensPadByExpertAccFrom cfg (countBucket cfg topkIds) = ntokensPadByExpertAcc cfg topkIds := by
  funext e
  unfold ntokensPadByExpertAccFrom ntokensPadByExpertAcc
  exact Finset.sum_congr rfl fun e' _ => ntokensPadByExpertFrom_countBucket cfg topkIds e'

theorem ntokensByExpertByRankAccFrom_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat) :
    ntokensByExpertByRankAccFrom (countBucket cfg topkIds) = ntokensByExpertByRankAcc cfg topkIds :=
  rfl

theorem mPadFrom_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat) :
    mPadFrom cfg (countBucket cfg topkIds) = mPad cfg topkIds := by
  unfold mPadFrom mPad
  exact Finset.sum_congr rfl fun e _ => ntokensPadByExpertFrom_countBucket cfg topkIds e

/-- Phase 4 padding buffer (`allgather_group_gemm_fixed.py:148-151`): writes `0xffffffff` (`-1`)
to every lane `o < M_pad` and leaves arbitrary `stale` memory untouched outside `[0, M_pad)`. -/
def padInitBuffer (mPad : Nat) (stale : Nat → Int) : Nat → Int :=
  fun o => if o < mPad then padSentinel else stale o

/-- One relaxed `atomic_add` + scatter `tl.store` step in Phase 5
(`allgather_group_gemm_fixed.py:153-169`), taking the Phase 3 prefix-sum tables
`padByExpertAcc` and `byExpertByRankAcc` derived from the Phase 2 histogram. -/
def scatterStep (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (padByExpertAcc : Nat → Nat) (byExpertByRankAcc : Nat → Nat → Nat)
    (st : Hist × (Nat → Int)) (t : Fin cfg.M) :
    Hist × (Nat → Int) :=
  let e := topkIds t.val
  let r := cfg.rankOf t.val
  let offByExpertPad := if e = 0 then 0 else padByExpertAcc (e - 1)
  let offInExpertByRank := if r = 0 then 0 else byExpertByRankAcc e (r - 1)
  let tokIdx := st.1 r e
  let dst := offByExpertPad + offInExpertByRank + tokIdx
  (histStep cfg topkIds st.1 t, fun o => if o = dst then (t.val : Int) else st.2 o)

/-- Phase 5 scatter execution along arbitrary atomic schedule `schedScatter`, starting from the
zeroed counter table (modelling the L147 counter reset) and Phase 4 buffer `init`. -/
def runScatterPhase (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (padByExpertAcc : Nat → Nat) (byExpertByRankAcc : Nat → Nat → Nat)
    (init : Nat → Int) (schedScatter : List (Fin cfg.M)) : Hist × (Nat → Int) :=
  schedScatter.foldl (scatterStep cfg topkIds padByExpertAcc byExpertByRankAcc) (fun _ _ => 0, init)

/-- Complete 5-phase model of `calc_sorted_gather_index_kernel`
(`allgather_group_gemm_fixed.py:89-169`), returning
`(ntokens_by_rank_by_expert, M_pad, sorted_pad_gather_index)`.
Phase 2 (`runHistPhase`) feeds Phase 3 (`ntokensPadByExpertAccFrom`, `ntokensByExpertByRankAccFrom`,
`mPadFrom`), whose outputs feed Phase 4 (`padInitBuffer`), Phase 5 (`runScatterPhase`), and the
returned `M_pad`. -/
def runCalcSortedGatherIndex (cfg : RoutingConfig) (topkIds : Nat → Nat) (stale : Nat → Int)
    (schedHist schedScatter : List (Fin cfg.M)) : Hist × Nat × (Nat → Int) :=
  let hist := runHistPhase cfg topkIds schedHist
  let padAcc := ntokensPadByExpertAccFrom cfg hist
  let rankAcc := ntokensByExpertByRankAccFrom hist
  let mp := mPadFrom cfg hist
  let init := padInitBuffer mp stale
  let (cnt, sorted) := runScatterPhase cfg topkIds padAcc rankAcc init schedScatter
  (cnt, mp, sorted)

/-- Distinct bucket-slot triples `(e, r, k)` map to distinct offsets in `sorted_pad_gather_index`. -/
theorem slotOffset_inj (cfg : RoutingConfig) (topkIds : Nat → Nat)
    {e₁ e₂ r₁ r₂ k₁ k₂ : Nat}
    (hr₁ : r₁ < cfg.tpSize) (hr₂ : r₂ < cfg.tpSize)
    (hk₁ : k₁ < countBucket cfg topkIds r₁ e₁) (hk₂ : k₂ < countBucket cfg topkIds r₂ e₂)
    (heq : expertPadStart cfg topkIds e₁ + rankStart cfg topkIds e₁ r₁ + k₁ =
      expertPadStart cfg topkIds e₂ + rankStart cfg topkIds e₂ r₂ + k₂) :
    e₁ = e₂ ∧ r₁ = r₂ ∧ k₁ = k₂ := by
  have hbnd : ∀ e r k, r < cfg.tpSize → k < countBucket cfg topkIds r e →
      rankStart cfg topkIds e r + k < padCountExpert cfg topkIds e := by
    intro e r k hr hk
    have h1 := rankStart_add_count_le cfg topkIds e hr
    have h2 := countExpert_le_padCountExpert cfg topkIds e
    omega
  have hb₁ := hbnd e₁ r₁ k₁ hr₁ hk₁
  have hb₂ := hbnd e₂ r₂ k₂ hr₂ hk₂
  have he : e₁ = e₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have hmono := expertPadStart_mono cfg topkIds (Nat.succ_le_of_lt hlt)
      rw [expertPadStart_succ] at hmono
      omega
    · have hmono := expertPadStart_mono cfg topkIds (Nat.succ_le_of_lt hgt)
      rw [expertPadStart_succ] at hmono
      omega
  subst he
  have hr : r₁ = r₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have hmono := rankStart_mono cfg topkIds e₁ (Nat.succ_le_of_lt hlt)
      rw [rankStart_succ] at hmono
      omega
    · have hmono := rankStart_mono cfg topkIds e₁ (Nat.succ_le_of_lt hgt)
      rw [rankStart_succ] at hmono
      omega
  subst hr
  exact ⟨rfl, rfl, by omega⟩

private theorem list_filter_length_le_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat)
    {l : List (Fin cfg.M)} (hnodup : l.Nodup) (r e : Nat) :
    (l.filter (fun t => decide (cfg.rankOf t.val = r ∧ topkIds t.val = e))).length ≤
      countBucket cfg topkIds r e := by
  unfold countBucket
  rw [← List.toFinset_card_of_nodup (hnodup.filter _)]
  apply Finset.card_le_card
  intro t ht
  simp only [List.mem_toFinset, List.mem_filter, decide_eq_true_eq] at ht
  simp [ht.2]

/-- Core inductive invariant of Phase 5 (`runScatterPhase`) along ANY `Nodup` prefix `l` of an
atomic schedule:
1. `cnt r e` equals the number of tokens in `l` belonging to bucket `(r, e)`.
2. Every token `t ∈ l` sits at a unique offset `expertPadStart e + rankStart e r + k` with
   `k < cnt r e`.
3. Conversely, every offset `expertPadStart e + rankStart e r + k` (`e < E`, `r < TP`,
   `k < cnt r e`) holds some `t ∈ l` with `topkIds t = e` and `rankOf t = r`.
4. Every offset NOT of that form still holds `init o`. -/
private theorem scatter_prefix_inv (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (hvalid : ValidTopkIds cfg topkIds) (init : Nat → Int) :
    ∀ l : List (Fin cfg.M), l.Nodup →
      let res := runScatterPhase cfg topkIds
        (ntokensPadByExpertAcc cfg topkIds) (ntokensByExpertByRankAcc cfg topkIds) init l
      (∀ r e, res.1 r e =
        (l.filter (fun t => decide (cfg.rankOf t.val = r ∧ topkIds t.val = e))).length) ∧
      (∀ t ∈ l, ∃ k < res.1 (cfg.rankOf t.val) (topkIds t.val),
        res.2 (expertPadStart cfg topkIds (topkIds t.val) +
          rankStart cfg topkIds (topkIds t.val) (cfg.rankOf t.val) + k) = (t.val : Int)) ∧
      (∀ e < cfg.numExperts, ∀ r < cfg.tpSize, ∀ k < res.1 r e,
        ∃ t ∈ l, cfg.rankOf t.val = r ∧ topkIds t.val = e ∧
          res.2 (expertPadStart cfg topkIds e + rankStart cfg topkIds e r + k) = (t.val : Int)) ∧
      (∀ o, (∀ e < cfg.numExperts, ∀ r < cfg.tpSize, ∀ k < res.1 r e,
          o ≠ expertPadStart cfg topkIds e + rankStart cfg topkIds e r + k) →
        res.2 o = init o) := by
  intro l
  induction l using List.reverseRecOn with
  | nil =>
    intro _
    refine ⟨fun _ _ => rfl, fun _ h => by simp at h,
      fun _ _ _ _ _ hk => by simp [runScatterPhase] at hk, fun _ _ => rfl⟩
  | append_singleton l t ih =>
    intro hnodup
    have hnodup_l : l.Nodup := (List.nodup_append.mp hnodup).1
    have ht_not_mem : t ∉ l := by
      have hdisj := (List.nodup_append.mp hnodup).2.2
      exact fun h => hdisj t h t (List.mem_singleton.mpr rfl) rfl
    obtain ⟨hcnt, htok, hslot, hframe⟩ := ih hnodup_l
    set padAcc := ntokensPadByExpertAcc cfg topkIds
    set rankAcc := ntokensByExpertByRankAcc cfg topkIds
    set prev := runScatterPhase cfg topkIds padAcc rankAcc init l with hprev
    have hstep : runScatterPhase cfg topkIds padAcc rankAcc init (l ++ [t]) =
        scatterStep cfg topkIds padAcc rankAcc prev t := by
      unfold runScatterPhase
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      rfl
    rw [hstep]
    set e₀ := topkIds t.val with he₀_def
    set r₀ := cfg.rankOf t.val with hr₀_def
    have he₀ : e₀ < cfg.numExperts := hvalid t.val t.isLt
    have hr₀ : r₀ < cfg.tpSize := cfg.rankOf_lt t.isLt
    set k₀ := prev.1 r₀ e₀ with hk₀_def
    have hk₀_lt : k₀ < countBucket cfg topkIds r₀ e₀ := by
      have hnodup_lt : (l ++ [t]).Nodup := hnodup
      have hle := list_filter_length_le_countBucket cfg topkIds hnodup_lt r₀ e₀
      rw [List.filter_append, List.length_append] at hle
      have h1 : ([t].filter (fun x => decide (cfg.rankOf x.val = r₀ ∧ topkIds x.val = e₀))).length = 1 := by
        simp only [List.filter_cons, List.filter_nil, ← hr₀_def, ← he₀_def, and_self, decide_true,
          ↓reduceIte, List.length_singleton]
      rw [h1, ← hcnt r₀ e₀] at hle
      omega
    set dst := expertPadStart cfg topkIds e₀ + rankStart cfg topkIds e₀ r₀ + k₀ with hdst_def
    have hdst_eq : (if e₀ = 0 then 0 else padAcc (e₀ - 1)) +
        (if r₀ = 0 then 0 else rankAcc e₀ (r₀ - 1)) + k₀ = dst := by
      rw [expertPadStart_eq_acc, rankStart_eq_acc]
    have hres_fst : (scatterStep cfg topkIds padAcc rankAcc prev t).1 = histStep cfg topkIds prev.1 t := rfl
    have hres_snd : ∀ o, (scatterStep cfg topkIds padAcc rankAcc prev t).2 o =
        if o = dst then (t.val : Int) else prev.2 o := by
      intro o
      simp only [scatterStep, ← he₀_def, ← hr₀_def, ← hk₀_def, hdst_eq]
    have hcnt' : ∀ r e, (scatterStep cfg topkIds padAcc rankAcc prev t).1 r e =
        ((l ++ [t]).filter (fun x => decide (cfg.rankOf x.val = r ∧ topkIds x.val = e))).length := by
      intro r e
      rw [hres_fst, List.filter_append, List.length_append]
      unfold histStep
      by_cases h : r = r₀ ∧ e = e₀
      · have h' : cfg.rankOf t.val = r ∧ topkIds t.val = e := ⟨h.1.symm, h.2.symm⟩
        rw [if_pos ⟨h.1, h.2⟩]
        simp only [List.filter_cons, List.filter_nil, h', and_self, decide_true, ↓reduceIte,
          List.length_singleton, hcnt r e]
      · have h' : ¬ (cfg.rankOf t.val = r ∧ topkIds t.val = e) := fun ⟨h1, h2⟩ => h ⟨h1.symm, h2.symm⟩
        rw [if_neg h]
        simp only [List.filter_cons, List.filter_nil, decide_eq_false h', Bool.false_eq_true,
          ↓reduceIte, List.length_nil, Nat.add_zero, hcnt r e]
    -- Every previously written offset is distinct from `dst`.
    have hdst_fresh : ∀ e < cfg.numExperts, ∀ r < cfg.tpSize, ∀ k < prev.1 r e,
        expertPadStart cfg topkIds e + rankStart cfg topkIds e r + k ≠ dst := by
      intro e he r hr k hk heq
      have hk_cb : k < countBucket cfg topkIds r e :=
        lt_of_lt_of_le hk (by rw [hcnt r e]; exact list_filter_length_le_countBucket cfg topkIds hnodup_l r e)
      obtain ⟨rfl, rfl, hkeq⟩ := slotOffset_inj cfg topkIds hr hr₀ hk_cb hk₀_lt heq
      omega
    refine ⟨hcnt', ?_, ?_, ?_⟩
    · intro x hx
      rcases List.mem_append.mp hx with hxl | hxt
      · obtain ⟨k, hk, hval⟩ := htok x hxl
        refine ⟨k, ?_, ?_⟩
        · rw [hres_fst]; unfold histStep
          split_ifs <;> omega
        · rw [hres_snd]
          have hne := hdst_fresh (topkIds x.val) (hvalid x.val x.isLt) (cfg.rankOf x.val)
            (cfg.rankOf_lt x.isLt) k hk
          rw [if_neg hne]
          exact hval
      · simp only [List.mem_singleton] at hxt
        subst hxt
        refine ⟨k₀, ?_, ?_⟩
        · rw [hres_fst]; simp [histStep, ← hr₀_def, ← he₀_def, ← hk₀_def]
        · rw [hres_snd, if_pos rfl]
    · intro e he r hr k hk
      rw [hres_fst] at hk
      unfold histStep at hk
      by_cases hre : r = r₀ ∧ e = e₀
      · rcases hre with ⟨rfl, rfl⟩
        simp only [← hr₀_def, ← he₀_def, and_self, ite_true] at hk
        by_cases hkk : k < k₀
        · obtain ⟨x, hxl, hxr, hxe, hxv⟩ := hslot e₀ he₀ r₀ hr₀ k hkk
          refine ⟨x, List.mem_append_left _ hxl, hxr, hxe, ?_⟩
          rw [hres_snd, if_neg (hdst_fresh e₀ he₀ r₀ hr₀ k hkk)]
          exact hxv
        · have hkeq : k = k₀ := by omega
          subst hkeq
          exact ⟨t, List.mem_append_right _ (List.mem_singleton.mpr rfl), rfl, rfl,
            by rw [hres_snd, if_pos rfl]⟩
      · have hne' : ¬ (r = cfg.rankOf t.val ∧ e = topkIds t.val) := hre
        rw [if_neg hne'] at hk
        obtain ⟨x, hxl, hxr, hxe, hxv⟩ := hslot e he r hr k hk
        refine ⟨x, List.mem_append_left _ hxl, hxr, hxe, ?_⟩
        rw [hres_snd, if_neg (hdst_fresh e he r hr k hk)]
        exact hxv
    · intro o ho
      rw [hres_snd]
      have hne_dst : o ≠ dst := by
        apply ho e₀ he₀ r₀ hr₀ k₀
        rw [hres_fst]; simp [histStep, ← hr₀_def, ← he₀_def, ← hk₀_def]
      rw [if_neg hne_dst]
      apply hframe o
      intro e he r hr k hk
      apply ho e he r hr k
      rw [hres_fst]; unfold histStep
      split_ifs <;> omega

/-- Pre-swizzle routing tables invariant established by `calc_sorted_gather_index_kernel`
(independent of the relaxed `atomic_add` order):
- `ntilesPad = Routing.ntilesPad cfg topkIds ≤ cfg.numBlockM`;
- every running tile `u < ntilesPad` has an in-range expert `preExpertIds u < numExperts`;
- every lane `(u, i)` holds either a valid slot `t < M` routed to `preExpertIds u` or the
  `0xffffffff` (`-1`) padding sentinel;
- every slot `t < M` sits in a **unique** lane `(u, i)` across all running tiles. -/
structure SortedGatherTables (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (ntilesPad : Nat) (sortedIds : Nat → Int) (preExpertIds : Nat → Nat) : Prop where
  ntiles_eq : ntilesPad = Routing.ntilesPad cfg topkIds
  pad_le : ntilesPad ≤ cfg.numBlockM
  expert_lt : ∀ u < ntilesPad, preExpertIds u < cfg.numExperts
  lane_valid_or_pad : ∀ u < ntilesPad, ∀ i < cfg.tileSizeM,
    (∃ t < cfg.M, sortedIds (u * cfg.tileSizeM + i) = (t : Int) ∧ topkIds t = preExpertIds u) ∨
    sortedIds (u * cfg.tileSizeM + i) = padSentinel
  cover : ∀ t < cfg.M, ∃! p : Nat × Nat, p.1 < ntilesPad ∧ p.2 < cfg.tileSizeM ∧
    sortedIds (p.1 * cfg.tileSizeM + p.2) = (t : Int)

/-- Rewrite lemma connecting the composed histogram → middle-phase → pad → scatter pipeline
to the specification prefix sums and `mPad` via `histPhase_order_independent`. -/
theorem runCalcSortedGatherIndex_eq_of_histSchedule (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (stale : Nat → Int) (schedHist schedScatter : List (Fin cfg.M))
    (hHist : IsAtomicSchedule cfg.M schedHist) :
    runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter =
      let mp := mPad cfg topkIds
      let init := padInitBuffer mp stale
      let (cnt, sorted) := runScatterPhase cfg topkIds
        (ntokensPadByExpertAcc cfg topkIds) (ntokensByExpertByRankAcc cfg topkIds)
        init schedScatter
      (cnt, mp, sorted) := by
  have hHist_eq : runHistPhase cfg topkIds schedHist = countBucket cfg topkIds :=
    funext fun r => funext fun e => histPhase_order_independent cfg topkIds schedHist hHist r e
  unfold runCalcSortedGatherIndex
  dsimp only
  rw [hHist_eq, ntokensPadByExpertAccFrom_countBucket,
    ntokensByExpertByRankAccFrom_countBucket, mPadFrom_countBucket]

/-- **Headline Part 1 theorem (atomic-order-independence of `calc_sorted_gather_index_kernel`)**:
for ANY `ValidTopkIds`, ANY pre-kernel stale memory `stale`, and ANY two atomic schedules
`schedHist` and `schedScatter` (`IsAtomicSchedule cfg.M`), `runCalcSortedGatherIndex` produces:
1. exact per-(rank, expert) counts `countBucket` (the `ntokens_by_rank_by_expert` input to
   `threadblock_swizzle_ag_moe_kernel`),
2. `M_pad = ntilesPad * TILE_SIZE_M`, and
3. `sorted_pad_gather_index` satisfying `SortedGatherTables`! -/
theorem calcSortedGatherIndex_order_independent (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (stale : Nat → Int) (schedHist schedScatter : List (Fin cfg.M))
    (hvalid : ValidTopkIds cfg topkIds)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter) :
    let out := runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter
    (∀ r e, out.1 r e = countBucket cfg topkIds r e) ∧
    out.2.1 = mPad cfg topkIds ∧
    SortedGatherTables cfg topkIds (ntilesPad cfg topkIds) out.2.2 (preExpertOfTile cfg topkIds) := by
  dsimp only
  rw [runCalcSortedGatherIndex_eq_of_histSchedule cfg topkIds stale schedHist schedScatter hHist]
  set padAcc := ntokensPadByExpertAcc cfg topkIds
  set rankAcc := ntokensByExpertByRankAcc cfg topkIds
  obtain ⟨hcnt, htok, hslot, hframe⟩ :=
    scatter_prefix_inv cfg topkIds hvalid (padInitBuffer (mPad cfg topkIds) stale)
      schedScatter hScatter.1
  have hcnt_eq : ∀ r e, (runScatterPhase cfg topkIds padAcc rankAcc
      (padInitBuffer (mPad cfg topkIds) stale) schedScatter).1 r e = countBucket cfg topkIds r e := by
    intro r e
    rw [hcnt r e]
    unfold countBucket
    rw [← List.toFinset_card_of_nodup (hScatter.1.filter _)]
    congr 1; ext t; simp [List.mem_toFinset, hScatter.2 t]
  set srt := (runScatterPhase cfg topkIds padAcc rankAcc
    (padInitBuffer (mPad cfg topkIds) stale) schedScatter).2
  refine ⟨hcnt_eq, rfl, ⟨rfl, ntilesPad_le_numBlockM cfg topkIds hvalid, ?_, ?_, ?_⟩⟩
  · intro u hu
    exact (preExpertOfTile_spec cfg topkIds hu).1
  · intro u hu i hi
    set o := u * cfg.tileSizeM + i with ho_def
    have ho_lt : o < mPad cfg topkIds := by
      rw [mPad_eq]
      have : (u + 1) * cfg.tileSizeM ≤ ntilesPad cfg topkIds * cfg.tileSizeM :=
        Nat.mul_le_mul_right cfg.tileSizeM hu
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
    by_cases hocc : ∃ e < cfg.numExperts, ∃ r < cfg.tpSize, ∃ k < countBucket cfg topkIds r e,
        o = expertPadStart cfg topkIds e + rankStart cfg topkIds e r + k
    · obtain ⟨e, he, r, hr, k, hk, ho_eq⟩ := hocc
      have hk' : k < (runScatterPhase cfg topkIds padAcc rankAcc
          (padInitBuffer (mPad cfg topkIds) stale) schedScatter).1 r e := by
        rw [hcnt_eq]; exact hk
      obtain ⟨t, -, -, hte, hval⟩ := hslot e he r hr k hk'
      -- Show `e = preExpertOfTile cfg topkIds u`.
      have hpad_lo : expertPadStart cfg topkIds e ≤ o := by omega
      have hpad_hi : o < expertPadStart cfg topkIds (e + 1) := by
        rw [expertPadStart_succ]
        have h1 := rankStart_add_count_le cfg topkIds e hr
        have h2 := countExpert_le_padCountExpert cfg topkIds e
        omega
      rw [expertPadStart_eq] at hpad_lo hpad_hi
      have htile_lo : expertTileStart cfg topkIds e ≤ u := by
        by_contra hlt
        push Not at hlt
        have : (u + 1) * cfg.tileSizeM ≤ expertTileStart cfg topkIds e * cfg.tileSizeM :=
          Nat.mul_le_mul_right cfg.tileSizeM hlt
        rw [Nat.add_mul, Nat.one_mul] at this
        omega
      have htile_hi : u < expertTileStart cfg topkIds (e + 1) := by
        by_contra hge
        push Not at hge
        have : expertTileStart cfg topkIds (e + 1) * cfg.tileSizeM ≤ u * cfg.tileSizeM :=
          Nat.mul_le_mul_right cfg.tileSizeM hge
        omega
      have he_eq : preExpertOfTile cfg topkIds u = e :=
        preExpertOfTile_eq_of_mem cfg topkIds he htile_lo htile_hi
      left
      exact ⟨t.val, t.isLt, by rw [ho_eq]; exact hval, hte.trans he_eq.symm⟩
    · right
      have hfr : srt o = padInitBuffer (mPad cfg topkIds) stale o := by
        apply hframe o
        intro e he r hr k hk heq
        rw [hcnt_eq] at hk
        exact hocc ⟨e, he, r, hr, k, hk, heq⟩
      change srt o = padSentinel
      rw [hfr, padInitBuffer, if_pos ho_lt]
  · intro t ht
    let ft : Fin cfg.M := ⟨t, ht⟩
    obtain ⟨k, hk, hval⟩ := htok ft (hScatter.2 ft)
    rw [hcnt_eq] at hk
    set e := topkIds t
    set r := cfg.rankOf t
    have he : e < cfg.numExperts := hvalid t ht
    have hr : r < cfg.tpSize := cfg.rankOf_lt ht
    set o := expertPadStart cfg topkIds e + rankStart cfg topkIds e r + k with ho_def
    have ho_lt : o < mPad cfg topkIds := by
      have h1 := rankStart_add_count_le cfg topkIds e hr
      have h2 := countExpert_le_padCountExpert cfg topkIds e
      have h3 : expertPadStart cfg topkIds (e + 1) ≤ mPad cfg topkIds :=
        expertPadStart_mono cfg topkIds (Nat.succ_le_of_lt he)
      rw [expertPadStart_succ] at h3
      omega
    have hu_lt : o / cfg.tileSizeM < ntilesPad cfg topkIds := by
      rw [Nat.div_lt_iff_lt_mul cfg.posTile, ← mPad_eq]
      exact ho_lt
    have hi_lt : o % cfg.tileSizeM < cfg.tileSizeM := Nat.mod_lt o cfg.posTile
    have hdivmod : o / cfg.tileSizeM * cfg.tileSizeM + o % cfg.tileSizeM = o := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod o cfg.tileSizeM
    refine ⟨(o / cfg.tileSizeM, o % cfg.tileSizeM), ⟨hu_lt, hi_lt, by rw [hdivmod]; exact hval⟩, ?_⟩
    rintro ⟨u', i'⟩ ⟨hu', hi', hval'⟩
    set o' := u' * cfg.tileSizeM + i' with ho'_def
    have hval'_srt : srt o' = (t : Int) := hval'
    have ho'_lt : o' < mPad cfg topkIds := by
      rw [mPad_eq]
      have : (u' + 1) * cfg.tileSizeM ≤ ntilesPad cfg topkIds * cfg.tileSizeM :=
        Nat.mul_le_mul_right cfg.tileSizeM hu'
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
    -- `o'` cannot be a padding lane because `srt o' = t ≥ 0` whereas `padSentinel = -1`.
    have hocc' : ∃ e' < cfg.numExperts, ∃ r' < cfg.tpSize, ∃ k' < countBucket cfg topkIds r' e',
        o' = expertPadStart cfg topkIds e' + rankStart cfg topkIds e' r' + k' := by
      by_contra hno
      have hfr : srt o' = padInitBuffer (mPad cfg topkIds) stale o' := by
        apply hframe o'
        intro e' he' r' hr' k' hk' heq
        rw [hcnt_eq] at hk'
        exact hno ⟨e', he', r', hr', k', hk', heq⟩
      rw [hfr, padInitBuffer, if_pos ho'_lt, padSentinel_eq_negOne] at hval'_srt
      omega
    obtain ⟨e', he', r', hr', k', hk', ho'_eq⟩ := hocc'
    -- Show `o' = o` by proving `e' = e`, `r' = r`, and `k' = k` (injectivity of slot assignment).
    have hk'_cnt : k' < (runScatterPhase cfg topkIds padAcc rankAcc
        (padInitBuffer (mPad cfg topkIds) stale) schedScatter).1 r' e' := by
      rw [hcnt_eq]; exact hk'
    obtain ⟨t', -, ht'r, ht'e, ht'val⟩ := hslot e' he' r' hr' k' hk'_cnt
    have ht'_eq : t'.val = t := by
      have : (t'.val : Int) = (t : Int) := ht'val.symm.trans (by rw [← ho'_eq]; exact hval'_srt)
      exact Int.ofNat.inj this
    have he'_eq : e' = e := by rw [← ht'e, ht'_eq]
    have hr'_eq : r' = r := by rw [← ht'r, ht'_eq]
    -- Both `k` and `k'` hold `t` in bucket `(r, e)`. Since `schedScatter` is `Nodup`, `t` was
    -- written at most once, so `k' = k`!
    have hk'_eq : k' = k := by
      by_contra hkne
      have huniq_val : ∀ (l : List (Fin cfg.M)), l.Nodup →
          ∀ (o₁ o₂ : Nat),
            (∃ e₁ < cfg.numExperts, ∃ r₁ < cfg.tpSize,
              ∃ k₁ < (runScatterPhase cfg topkIds padAcc rankAcc
                (padInitBuffer (mPad cfg topkIds) stale) l).1 r₁ e₁,
              o₁ = expertPadStart cfg topkIds e₁ + rankStart cfg topkIds e₁ r₁ + k₁) →
            (∃ e₂ < cfg.numExperts, ∃ r₂ < cfg.tpSize,
              ∃ k₂ < (runScatterPhase cfg topkIds padAcc rankAcc
                (padInitBuffer (mPad cfg topkIds) stale) l).1 r₂ e₂,
              o₂ = expertPadStart cfg topkIds e₂ + rankStart cfg topkIds e₂ r₂ + k₂) →
            (runScatterPhase cfg topkIds padAcc rankAcc
              (padInitBuffer (mPad cfg topkIds) stale) l).2 o₁ =
              (runScatterPhase cfg topkIds padAcc rankAcc
                (padInitBuffer (mPad cfg topkIds) stale) l).2 o₂ →
            o₁ = o₂ := by
        intro l
        induction l using List.reverseRecOn with
        | nil =>
          intro _ _ _ ⟨_, _, _, _, _, hk1, _⟩ _ _
          simp [runScatterPhase] at hk1
        | append_singleton l x ihl =>
          intro hnd o₁ o₂ h₁ h₂ hveq
          have hnd_l : l.Nodup := (List.nodup_append.mp hnd).1
          have hx_nmem : x ∉ l := fun hm =>
            (List.nodup_append.mp hnd).2.2 x hm x (List.mem_singleton.mpr rfl) rfl
          obtain ⟨hcntL, -, hslotL, -⟩ :=
            scatter_prefix_inv cfg topkIds hvalid (padInitBuffer (mPad cfg topkIds) stale) l hnd_l
          set prev := runScatterPhase cfg topkIds padAcc rankAcc
            (padInitBuffer (mPad cfg topkIds) stale) l
          have hstep : runScatterPhase cfg topkIds padAcc rankAcc
              (padInitBuffer (mPad cfg topkIds) stale) (l ++ [x]) =
              scatterStep cfg topkIds padAcc rankAcc prev x := by
            unfold runScatterPhase; rw [List.foldl_append, List.foldl_cons, List.foldl_nil]; rfl
          rw [hstep] at h₁ h₂ hveq
          set ex := topkIds x.val with hex_def
          set rx := cfg.rankOf x.val with hrx_def
          set kx := prev.1 rx ex with hkx_def
          set dstx := expertPadStart cfg topkIds ex + rankStart cfg topkIds ex rx + kx
          have hex : ex < cfg.numExperts := hvalid x.val x.isLt
          have hrx : rx < cfg.tpSize := cfg.rankOf_lt x.isLt
          have hkx_lt : kx < countBucket cfg topkIds rx ex := by
            have hle := list_filter_length_le_countBucket cfg topkIds hnd rx ex
            rw [List.filter_append, List.length_append] at hle
            have h1 : ([x].filter (fun y => decide (cfg.rankOf y.val = rx ∧ topkIds y.val = ex))).length = 1 := by
              simp only [List.filter_cons, List.filter_nil, ← hrx_def, ← hex_def, and_self,
                decide_true, ↓reduceIte, List.length_singleton]
            rw [h1, ← hcntL rx ex] at hle; omega
          have hstep_snd : ∀ o, (scatterStep cfg topkIds padAcc rankAcc prev x).2 o =
              if o = dstx then (x.val : Int) else prev.2 o := by
            intro o
            simp only [scatterStep, padAcc, rankAcc, expertPadStart_eq_acc, rankStart_eq_acc]
            rfl
          have hsplit_occ : ∀ o,
              (∃ e₁ < cfg.numExperts, ∃ r₁ < cfg.tpSize,
                ∃ k₁ < (scatterStep cfg topkIds padAcc rankAcc prev x).1 r₁ e₁,
                o = expertPadStart cfg topkIds e₁ + rankStart cfg topkIds e₁ r₁ + k₁) →
              o = dstx ∨
              (o ≠ dstx ∧ ∃ e₁ < cfg.numExperts, ∃ r₁ < cfg.tpSize,
                ∃ k₁ < prev.1 r₁ e₁,
                o = expertPadStart cfg topkIds e₁ + rankStart cfg topkIds e₁ r₁ + k₁) := by
            intro o ⟨e₁, he₁, r₁, hr₁, k₁, hk₁, hoeq⟩
            change k₁ < histStep cfg topkIds prev.1 x r₁ e₁ at hk₁
            unfold histStep at hk₁
            by_cases hre : r₁ = rx ∧ e₁ = ex
            · rcases hre with ⟨rfl, rfl⟩
              rw [if_pos ⟨rfl, rfl⟩] at hk₁
              by_cases hkl : k₁ < kx
              · right
                have hne : o ≠ dstx := by
                  rw [hoeq]; intro h
                  have hk1_cb : k₁ < countBucket cfg topkIds rx ex :=
                    lt_of_lt_of_le hkl (by change prev.1 rx ex ≤ _; rw [hcntL]; exact list_filter_length_le_countBucket cfg topkIds hnd_l rx ex)
                  obtain ⟨_, _, hk_eq⟩ := slotOffset_inj cfg topkIds hrx hrx hk1_cb hkx_lt h
                  omega
                exact ⟨hne, ex, hex, rx, hrx, k₁, hkl, hoeq⟩
              · left
                have hk_eq : k₁ = kx := by omega
                rw [hoeq, hk_eq]
            · rw [if_neg hre] at hk₁
              right
              have hne : o ≠ dstx := by
                rw [hoeq]; intro h
                have hk1_cb : k₁ < countBucket cfg topkIds r₁ e₁ :=
                  lt_of_lt_of_le hk₁ (by rw [hcntL]; exact list_filter_length_le_countBucket cfg topkIds hnd_l r₁ e₁)
                obtain ⟨heq1, hrq1, _⟩ := slotOffset_inj cfg topkIds hr₁ hrx hk1_cb hkx_lt h
                exact hre ⟨hrq1, heq1⟩
              exact ⟨hne, e₁, he₁, r₁, hr₁, k₁, hk₁, hoeq⟩
          have hprev_ne_x : ∀ o,
              (∃ e₁ < cfg.numExperts, ∃ r₁ < cfg.tpSize, ∃ k₁ < prev.1 r₁ e₁,
                o = expertPadStart cfg topkIds e₁ + rankStart cfg topkIds e₁ r₁ + k₁) →
              prev.2 o ≠ (x.val : Int) := by
            intro o ⟨e₁, he₁, r₁, hr₁, k₁, hk₁, hoeq⟩ hvx
            obtain ⟨y, hyl, -, -, hyv⟩ := hslotL e₁ he₁ r₁ hr₁ k₁ hk₁
            rw [hoeq, hyv] at hvx
            have hyx : y = x := Fin.ext (Int.ofNat.inj hvx)
            exact hx_nmem (hyx ▸ hyl)
          rcases hsplit_occ o₁ h₁ with rfl | ⟨hne1, hp1⟩ <;>
          rcases hsplit_occ o₂ h₂ with rfl | ⟨hne2, hp2⟩
          · rfl
          · rw [hstep_snd, if_pos rfl, hstep_snd, if_neg hne2] at hveq
            exact absurd hveq.symm (hprev_ne_x o₂ hp2)
          · rw [hstep_snd, if_neg hne1, hstep_snd, if_pos rfl] at hveq
            exact absurd hveq (hprev_ne_x o₁ hp1)
          · rw [hstep_snd, if_neg hne1, hstep_snd, if_neg hne2] at hveq
            exact ihl hnd_l o₁ o₂ hp1 hp2 hveq
      have ho_eq_o' : o = o' := huniq_val schedScatter hScatter.1 o o'
        ⟨e, he, r, hr, k, by rw [hcnt_eq]; exact hk, rfl⟩
        ⟨e', he', r', hr', k', hk'_cnt, ho'_eq⟩
        (hval.trans hval'_srt.symm)
      rw [ho'_eq, he'_eq, hr'_eq] at ho_eq_o'
      omega
    have ho'_eq_o : o' = o := by rw [ho'_eq, he'_eq, hr'_eq, hk'_eq]
    apply Prod.ext
    · have : u' = o' / cfg.tileSizeM := by
        rw [ho'_def, Nat.mul_comm u', Nat.mul_add_div cfg.posTile, Nat.div_eq_of_lt hi', Nat.add_zero]
      rw [this, ho'_eq_o]
    · have : i' = o' % cfg.tileSizeM := by
        rw [ho'_def, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hi']
      rw [this, ho'_eq_o]

#axiomsClean ntilesPad_le_numBlockM
#axiomsClean histPhase_order_independent
#axiomsClean calcSortedGatherIndex_order_independent

/--
info: Trust assumptions used by calcSortedGatherIndex_order_independent:
  none
-/
#guard_msgs in
#print_trust_assumptions calcSortedGatherIndex_order_independent

/-! ## Section 4: Quoted-source structural correspondence (`RoutingSources.lean`) -/

/-- `histPhase` (`RoutingSources.lean`, fixed listing 105–109, 122–129) lowers by `rfl` to:
prelude code, a `Node.loop` over `n` containing a relaxed GPU `atomic_add` site
(`Mode.atomic .gpu .relaxed`, `MemoryOp.add`), and a trailing `__syncthreads()` CTA barrier site. -/
theorem histPhase_structure
    (topk sorted padAcc cnt rankAcc mpad : RegionName)
    (TP E TOPK TM BS : Nat) (ntokens : Int) :
    ∃ pre loopPre atomicSite barSite,
      (histPhase topk sorted padAcc cnt rankAcc mpad TP E TOPK TM BS ntokens).nodes =
        [.code pre,
         .loop "n" (.intRange "__triton_dist_control_5_start" "__triton_dist_control_5_stop"
            "__triton_dist_control_5_step")
           [.code loopPre, .site atomicSite],
         .site barSite] ∧
      (∃ ptr mask inc, atomicSite.call =
        .extra (.memory ptr mask (.atomic .gpu .relaxed) (.add inc))) ∧
      barSite.call = .extra .barrier :=
  ⟨_, _, _, _, rfl, ⟨_, _, _, rfl⟩, rfl⟩

/-- `padPhase` (`RoutingSources.lean`, fixed listing 148–151) lowers by `rfl` to a single `.code`
node followed by a `__syncthreads()` CTA barrier site (node shape only; the `0xffffffff` padding
store inside `stmts` is checked against the Python AST by `check_sources.py`, not by this Lean
statement). -/
theorem padPhase_structure (sorted : RegionName) (BS : Nat) (mPad : Int) :
    ∃ stmts barSite,
      (padPhase sorted BS mPad).nodes = [.code stmts, .site barSite] ∧
      barSite.call = .extra .barrier :=
  ⟨_, _, rfl, rfl⟩

/-- `scatterPhase` (`RoutingSources.lean`, fixed listing 105–109, 153–169) lowers by `rfl` to:
prelude code followed by a `Node.loop` over `n` whose body computes the prefix-sum offsets, issues a
relaxed GPU `atomic_add` returning `token_index_in_rank_in_expert`, and executes the scatter store
into `sorted_pad_gather_index_ptr`. -/
theorem scatterPhase_structure
    (topk sorted padAcc cnt rankAcc mpad : RegionName)
    (TP E TOPK TM BS : Nat) (ntokens : Int) :
    ∃ pre loopPre atomicSite loopPost,
      (scatterPhase topk sorted padAcc cnt rankAcc mpad TP E TOPK TM BS ntokens).nodes =
        [.code pre,
         .loop "n" (.intRange "__triton_dist_control_5_start" "__triton_dist_control_5_stop"
            "__triton_dist_control_5_step")
           [.code loopPre, .site atomicSite, .code loopPost]] ∧
      (∃ ptr mask inc, atomicSite.call =
        .extra (.memory ptr mask (.atomic .gpu .relaxed) (.add inc))) ∧
      atomicSite.dest.isSome = Bool.true :=
  ⟨_, _, _, _, rfl, ⟨_, _, _, rfl⟩, rfl⟩

#axiomsClean histPhase_structure
#axiomsClean padPhase_structure
#axiomsClean scatterPhase_structure

/-! ## Section 5: `SwizzlePerm` (un-vendored swizzle kernel contract) and `RoutingTables` bridge -/

/-- Contract for the un-vendored `threadblock_swizzle_ag_moe_kernel`
(`triton_dist.kernels.nvidia.threadblock_swizzle_ag_moe_triton` at pin `7908e4ea`, launched at
`allgather_group_gemm_fixed.py:238-259`, remaining as Part 2 of #1446):
given `ntilesPad` and the pre-swizzle tile-to-expert map `preExpertIds`, the swizzle kernel writes a
bijection `perm : Equiv.Perm (Fin ntilesPad)` into `tiled_m` and the matching expert IDs
`expert_ids[pm] = preExpertIds (perm pm)`. -/
def SwizzlePerm (ntilesPad : Nat) (preExpertIds : Nat → Nat)
    (tiledM expertIds : Nat → Int) : Prop :=
  ∃ perm : Equiv.Perm (Fin ntilesPad),
    (∀ pm (h : pm < ntilesPad), tiledM pm = ((perm ⟨pm, h⟩).val : Int)) ∧
    (∀ pm (h : pm < ntilesPad), expertIds pm = (preExpertIds (perm ⟨pm, h⟩).val : Int))

/-- Identity swizzle (`tiled_m[pm] = pm`, `expert_ids[pm] = preExpertIds[pm]`) satisfies
`SwizzlePerm`. -/
theorem swizzlePerm_id (ntilesPad : Nat) (preExpertIds : Nat → Nat) :
    SwizzlePerm ntilesPad preExpertIds (fun pm => (pm : Int)) (fun pm => (preExpertIds pm : Int)) :=
  ⟨Equiv.refl _, fun _ _ => rfl, fun _ _ => rfl⟩

/-- **Composition theorem**: `SortedGatherTables` (proved for `calc_sorted_gather_index_kernel`)
composed with `SwizzlePerm` (contract for `threadblock_swizzle_ag_moe_kernel`) discharges D6's
`RoutingTables` premise with `expertOf := topkIds`. Zero extra trust assumptions. -/
theorem sortedGatherTables_swizzle_discharges_routingTables
    (cfg : RoutingConfig) (topkIds : Nat → Nat) (ntp : Nat)
    (sortedIds tiledM expertIds : Nat → Int) (preExpertIds : Nat → Nat)
    (hsorted : SortedGatherTables cfg topkIds ntp sortedIds preExpertIds)
    (hswiz : SwizzlePerm ntp preExpertIds tiledM expertIds) :
    RoutingTables cfg.M cfg.tileSizeM ntp cfg.numBlockM tiledM sortedIds expertIds topkIds := by
  obtain ⟨perm, htiled, hexpert⟩ := hswiz
  refine ⟨hsorted.pad_le, ?_, ?_, ?_, ?_⟩
  · intro pm hpm
    rw [htiled pm hpm]
    exact Int.natCast_nonneg _
  · intro pm hpm
    rw [hexpert pm hpm]
    exact Int.natCast_nonneg _
  · intro pm hpm i hi t ht hval
    rw [htiled pm hpm, Int.toNat_natCast] at hval
    rw [hexpert pm hpm, Int.toNat_natCast]
    set u := (perm ⟨pm, hpm⟩).val
    have hu : u < ntp := (perm ⟨pm, hpm⟩).isLt
    rcases hsorted.lane_valid_or_pad u hu i hi with ⟨t', -, ht'val, ht'exp⟩ | hpad
    · have : (t' : Int) = (t : Int) := ht'val.symm.trans hval
      have : t' = t := Int.ofNat.inj this
      subst this
      exact ht'exp
    · rw [hpad, padSentinel_eq_negOne] at hval
      omega
  · intro t ht
    obtain ⟨⟨u, i⟩, ⟨hu, hi, hval⟩, huniq⟩ := hsorted.cover t ht
    let pmFin : Fin ntp := perm.symm ⟨u, hu⟩
    have hperm_pm : perm pmFin = ⟨u, hu⟩ := perm.apply_symm_apply ⟨u, hu⟩
    refine ⟨(pmFin.val, i), ⟨pmFin.isLt, hi, ?_⟩, ?_⟩
    · rw [htiled pmFin.val pmFin.isLt, Int.toNat_natCast]
      have hval_eq : (perm ⟨pmFin.val, pmFin.isLt⟩).val = u := congrArg Fin.val hperm_pm
      rw [hval_eq]
      exact hval
    · rintro ⟨pm', i'⟩ ⟨hpm', hi', hval'⟩
      rw [htiled pm' hpm', Int.toNat_natCast] at hval'
      have hp_eq : ((perm ⟨pm', hpm'⟩).val, i') = (u, i) :=
        huniq ((perm ⟨pm', hpm'⟩).val, i') ⟨(perm ⟨pm', hpm'⟩).isLt, hi', hval'⟩
      have hu_eq : (perm ⟨pm', hpm'⟩).val = u := congrArg Prod.fst hp_eq
      have hi_eq : i' = i := congrArg Prod.snd hp_eq
      have hfin : perm ⟨pm', hpm'⟩ = ⟨u, hu⟩ := Fin.ext hu_eq
      have hpm_fin : (⟨pm', hpm'⟩ : Fin ntp) = pmFin := by
        calc (⟨pm', hpm'⟩ : Fin ntp) = perm.symm (perm ⟨pm', hpm'⟩) := (perm.symm_apply_apply _).symm
          _ = perm.symm ⟨u, hu⟩ := by rw [hfin]
          _ = pmFin := rfl
      exact Prod.ext (congrArg Fin.val hpm_fin) hi_eq

/-- **End-to-end Part 1 + Swizzle discharge of `RoutingTables`**: for ANY atomic schedules
`schedHist`, `schedScatter` of `calc_sorted_gather_index_kernel` and ANY `SwizzlePerm` for
`threadblock_swizzle_ag_moe_kernel`, the produced tables satisfy D6's `RoutingTables`. -/
theorem calcSortedGatherIndex_swizzle_discharges_routingTables
    (cfg : RoutingConfig) (topkIds : Nat → Nat) (stale : Nat → Int)
    (schedHist schedScatter : List (Fin cfg.M))
    (tiledM expertIds : Nat → Int)
    (hvalid : ValidTopkIds cfg topkIds)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hswiz : SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds) tiledM expertIds) :
    RoutingTables cfg.M cfg.tileSizeM (ntilesPad cfg topkIds) cfg.numBlockM
      tiledM (runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter).2.2
      expertIds topkIds :=
  sortedGatherTables_swizzle_discharges_routingTables cfg topkIds (ntilesPad cfg topkIds)
    (runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter).2.2 tiledM expertIds
    (preExpertOfTile cfg topkIds)
    (calcSortedGatherIndex_order_independent cfg topkIds stale schedHist schedScatter
      hvalid hHist hScatter).2.2
    hswiz

#axiomsClean sortedGatherTables_swizzle_discharges_routingTables
#axiomsClean calcSortedGatherIndex_swizzle_discharges_routingTables

/--
info: Trust assumptions used by calcSortedGatherIndex_swizzle_discharges_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions calcSortedGatherIndex_swizzle_discharges_routingTables

/-! ## Section 6: Whole-launch bridge into D6 `consumer_launch` and `consumer_barrier_launch` -/

/-- **Whole-launch bridge into signed `Consumer.consumer_launch`**:
discharges `RoutingTables` from `calc_sorted_gather_index_kernel` (for ANY atomic schedules
`schedHist`, `schedScatter`) + `SwizzlePerm` (un-vendored `threadblock_swizzle_ag_moe_kernel`),
yielding the full 6-part distributed judgment (`SoundLaunch`, `DRF`, `¬ Fault`, `ImplementsAll`,
`CanCompleteFromEveryPrefix`, `Completes`) on signed `consumerLaunch` with `expertOf := topkIds`.
The stream handoff from the routing kernels (`allgather_group_gemm_fixed.py:186, 238`) into the
consumer's starting memory `σ₀` (L456) is carried by the premises `hsorted_mem`, `hswiz`, and
`hntp`. -/
theorem routing_to_consumer_launch (σ₀ : DistState) (rank : Rank)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (a b c sorted experts tiled ntiles : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat) (stale : Nat → Int)
    (schedHist schedScatter : List (Fin cfg.M))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hvalid : ValidTopkIds cfg topkIds)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hsorted_mem : tbl (σ₀.view (gridAgent rank 0)) sorted =
      (runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter).2.2)
    (hswiz : SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds)
      (tbl (σ₀.view (gridAgent rank 0)) tiled) (tbl (σ₀.view (gridAgent rank 0)) experts))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntilesPad cfg topkIds)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (bufs : LaunchBuffers a b c sorted experts tiled ntiles)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let g := cfg.toShape K bk posBk
    let l := consumerLaunch a b c sorted experts tiled ntiles cfg.tileSizeM BN g.bk G g.topk g.M
      N g.K sam sak sbe sbk sbn scm scn rank (cfg.numBlockM * ((N + BN - 1) / BN)) symm reach w
    SoundLaunch l ∧ DRF l σ₀ ∧ (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
    ImplementsAll l σ₀ (fun f =>
      (∀ (t : Fin g.M) (n : Nat), n < N → f.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ =
        MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) b sbe sbk sbn)
          topkIds t n))) ∧
      (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, c, t.val * scm + n * scn⟩) →
        f.mem.cell y = σ₀.cell y)) ∧
    CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ := by
  have hroute : RoutingTables (cfg.toShape K bk posBk).M cfg.tileSizeM (ntilesPad cfg topkIds)
      cfg.numBlockM (tbl (σ₀.view (gridAgent rank 0)) tiled)
      (tbl (σ₀.view (gridAgent rank 0)) sorted) (tbl (σ₀.view (gridAgent rank 0)) experts)
      topkIds := by
    rw [hsorted_mem]
    exact calcSortedGatherIndex_swizzle_discharges_routingTables cfg topkIds stale schedHist
      schedScatter _ _ hvalid hHist hScatter hswiz
  exact consumer_launch σ₀ rank (cfg.toShape K bk posBk) a b c sorted experts tiled ntiles
    cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn cfg.numBlockM (ntilesPad cfg topkIds)
    x r topkIds symm reach w host bufs hgrid hntp hroute hgather gsrc

/-- **Whole-launch bridge into post-#1432 `Consumer.consumer_barrier_launch`**:
discharges `RoutingTables` from `calc_sorted_gather_index_kernel` + `SwizzlePerm` directly into
the frontend launch across `__syncthreads()` (`barrierLaunch`). The stream handoff from the routing
kernels (L186, L238) into the consumer's starting memory `σ₀` (L456) is carried by the premises
`hsorted_mem`, `hswiz`, and `hntp`. -/
theorem routing_to_consumer_barrier_launch (σ₀ : DistState) (rank : Rank)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat) (stale : Nat → Int)
    (schedHist schedScatter : List (Fin cfg.M))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hvalid : ValidTopkIds cfg topkIds)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hsorted_mem : tbl (σ₀.view (gridAgent rank 0)) sorted =
      (runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter).2.2)
    (hswiz : SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds)
      (tbl (σ₀.view (gridAgent rank 0)) tiled) (tbl (σ₀.view (gridAgent rank 0)) experts))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntilesPad cfg topkIds)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (bufs : LaunchBuffers a b c sorted experts tiled ntiles)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let g := cfg.toShape K bk posBk
    let l := barrierLaunch a b c bar sorted experts tiled segS segE ntiles cfg.tileSizeM BN g.bk G
      g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank (cfg.numBlockM * ((N + BN - 1) / BN))
      symm reach w
    SoundLaunch l ∧ DRF l σ₀ ∧ (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
    ImplementsAll l σ₀ (fun f =>
      (∀ (t : Fin g.M) (n : Nat), n < N → f.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ =
        MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) b sbe sbk sbn)
          topkIds t n))) ∧
      (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, c, t.val * scm + n * scn⟩) →
        f.mem.cell y = σ₀.cell y)) ∧
    CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ := by
  have hroute : RoutingTables (cfg.toShape K bk posBk).M cfg.tileSizeM (ntilesPad cfg topkIds)
      cfg.numBlockM (tbl (σ₀.view (gridAgent rank 0)) tiled)
      (tbl (σ₀.view (gridAgent rank 0)) sorted) (tbl (σ₀.view (gridAgent rank 0)) experts)
      topkIds := by
    rw [hsorted_mem]
    exact calcSortedGatherIndex_swizzle_discharges_routingTables cfg topkIds stale schedHist
      schedScatter _ _ hvalid hHist hScatter hswiz
  exact consumer_barrier_launch σ₀ rank (cfg.toShape K bk posBk) a b c bar sorted experts tiled
    segS segE ntiles cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn cfg.numBlockM
    (ntilesPad cfg topkIds) x r topkIds symm reach w host bufs hgrid hntp hroute hgather gsrc

/-- **Atomic-order independence of consumer output**: for ANY two atomic interleavings
`(schedHist₁, schedScatter₁)` and `(schedHist₂, schedScatter₂)` of `calc_sorted_gather_index_kernel`
and ANY valid `SwizzlePerm` (even different swizzle permutations!), both launches are DRF and
complete, and EVERY complete run from `σ₁` and EVERY complete run from `σ₂` write the **exact same**
output cell at every `(t, n)` (`t < M`, `n < N`). The stream handoff into `σ₁` and `σ₂` is carried
by `hsorted₁`/`hsorted₂`, `hswiz₁`/`hswiz₂`, and `hntp₁`/`hntp₂`. -/
theorem atomic_order_independent_consumer_output
    (σ₁ σ₂ : DistState) (rank : Rank)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (a b c sorted experts tiled ntiles : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat) (stale₁ stale₂ : Nat → Int)
    (schedHist₁ schedScatter₁ schedHist₂ schedScatter₂ : List (Fin cfg.M))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hvalid : ValidTopkIds cfg topkIds)
    (hHist₁ : IsAtomicSchedule cfg.M schedHist₁) (hScatter₁ : IsAtomicSchedule cfg.M schedScatter₁)
    (hHist₂ : IsAtomicSchedule cfg.M schedHist₂) (hScatter₂ : IsAtomicSchedule cfg.M schedScatter₂)
    (hsorted₁ : tbl (σ₁.view (gridAgent rank 0)) sorted =
      (runCalcSortedGatherIndex cfg topkIds stale₁ schedHist₁ schedScatter₁).2.2)
    (hsorted₂ : tbl (σ₂.view (gridAgent rank 0)) sorted =
      (runCalcSortedGatherIndex cfg topkIds stale₂ schedHist₂ schedScatter₂).2.2)
    (hswiz₁ : SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds)
      (tbl (σ₁.view (gridAgent rank 0)) tiled) (tbl (σ₁.view (gridAgent rank 0)) experts))
    (hswiz₂ : SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds)
      (tbl (σ₂.view (gridAgent rank 0)) tiled) (tbl (σ₂.view (gridAgent rank 0)) experts))
    (hntp₁ : tbl (σ₁.view (gridAgent rank 0)) ntiles 0 = ntilesPad cfg topkIds)
    (hntp₂ : tbl (σ₂.view (gridAgent rank 0)) ntiles 0 = ntilesPad cfg topkIds)
    (hweights : wOf (σ₁.view (gridAgent rank 0)) b sbe sbk sbn =
      wOf (σ₂.view (gridAgent rank 0)) b sbe sbk sbn)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (bufs : LaunchBuffers a b c sorted experts tiled ntiles)
    (hgrid₁ : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₁.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgrid₂ : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₂.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather₁ : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₁.view (gridAgent rank 0)) a sam sak))
    (hgather₂ : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₂.view (gridAgent rank 0)) a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let g := cfg.toShape K bk posBk
    let l := consumerLaunch a b c sorted experts tiled ntiles cfg.tileSizeM BN g.bk G g.topk g.M
      N g.K sam sak sbe sbk sbn scm scn rank (cfg.numBlockM * ((N + BN - 1) / BN)) symm reach w
    DRF l σ₁ ∧ Completes l σ₁ ∧ DRF l σ₂ ∧ Completes l σ₂ ∧
    ∀ s₁ f₁, Run l (l.initial σ₁) s₁ f₁ → Complete f₁ →
    ∀ s₂ f₂, Run l (l.initial σ₂) s₂ f₂ → Complete f₂ →
    ∀ (t : Fin g.M) (n : Nat), n < N →
      f₁.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ =
        f₂.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ := by
  intro g l
  obtain ⟨-, hDRF₁, -, hImpl₁, -, hComp₁⟩ :=
    routing_to_consumer_launch σ₁ rank cfg K bk posBk a b c sorted experts tiled ntiles
      BN G N sam sak sbe sbk sbn scm scn topkIds stale₁ schedHist₁ schedScatter₁ x r symm reach w
      hvalid hHist₁ hScatter₁ hsorted₁ hswiz₁ hntp₁ host bufs hgrid₁ hgather₁ gsrc
  obtain ⟨-, hDRF₂, -, hImpl₂, -, hComp₂⟩ :=
    routing_to_consumer_launch σ₂ rank cfg K bk posBk a b c sorted experts tiled ntiles
      BN G N sam sak sbe sbk sbn scm scn topkIds stale₂ schedHist₂ schedScatter₂ x r symm reach w
      hvalid hHist₂ hScatter₂ hsorted₂ hswiz₂ hntp₂ host bufs hgrid₂ hgather₂ gsrc
  refine ⟨hDRF₁, hComp₁, hDRF₂, hComp₂, fun s₁ f₁ hr₁ hd₁ s₂ f₂ hr₂ hd₂ t n hn => ?_⟩
  rw [(hImpl₁.2 s₁ f₁ hr₁ hd₁).1 t n hn, (hImpl₂.2 s₂ f₂ hr₂ hd₂).1 t n hn, hweights]

#axiomsClean routing_to_consumer_launch
#axiomsClean routing_to_consumer_barrier_launch
#axiomsClean atomic_order_independent_consumer_output

/--
info: Trust assumptions used by routing_to_consumer_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_to_consumer_launch

/--
info: Trust assumptions used by routing_to_consumer_barrier_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_to_consumer_barrier_launch

/--
info: Trust assumptions used by atomic_order_independent_consumer_output:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions atomic_order_independent_consumer_output

/-! ## Section 7: Non-vacuous concrete instance (two distinct atomic orders, same output!) -/

/-- Concrete routing geometry: 2 ranks, 2 rows/rank (`M = 4`, `M_per_rank = 2`), `TOP_K = 1`,
2 experts, `BLOCK_SIZE_M = 2`. Dispatcher `num_block_m = cdiv(4, 2) + 2 - 1 = 3`. -/
def demoCfg : RoutingConfig where
  tpSize := 2
  rows := 2
  topk := 1
  numExperts := 2
  tileSizeM := 2
  posTp := by decide
  posRows := by decide
  posTopk := by decide
  posExperts := by decide
  posTile := by decide

/-- Concrete `full_topk_ids = [0, 0, 0, 1]`:
- Rank 0 owns slots `{0, 1}`, both routed to expert `0` (2 tokens in bucket `(0, 0)`!).
- Rank 1 owns slots `{2, 3}`: slot `2` → expert `0`, slot `3` → expert `1`.
- Expert 0 has 3 tokens → 2 padded tiles (4 lanes, 1 padding `-1` at offset 3).
- Expert 1 has 1 token → 1 padded tile (2 lanes, 1 padding `-1` at offset 5).
- `ntilesPad = 3 = numBlockM` (exact tight bound!). -/
def demoTopkIds : Nat → Nat := fun t => if t = 3 then 1 else 0

theorem demoTopkIds_valid : ValidTopkIds demoCfg demoTopkIds := by
  intro t ht
  simp only [demoCfg, RoutingConfig.M] at ht
  simp only [demoTopkIds, demoCfg]
  split_ifs <;> omega

/-- First atomic arrival order: `[0, 1, 2, 3]` (slot 0 wins `atomic_add` before slot 1). -/
def demoSchedA : List (Fin demoCfg.M) :=
  [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩]

/-- Second atomic arrival order: `[1, 0, 2, 3]` (slot 1 wins `atomic_add` before slot 0). -/
def demoSchedB : List (Fin demoCfg.M) :=
  [⟨1, by decide⟩, ⟨0, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩]

theorem demoSchedA_isAtomic : IsAtomicSchedule demoCfg.M demoSchedA := by
  refine ⟨by decide, fun t => ?_⟩
  rcases t with ⟨v, hv⟩
  have hv4 : v < 4 := hv
  interval_cases v <;> simp [demoSchedA]

theorem demoSchedB_isAtomic : IsAtomicSchedule demoCfg.M demoSchedB := by
  refine ⟨by decide, fun t => ?_⟩
  rcases t with ⟨v, hv⟩
  have hv4 : v < 4 := hv
  interval_cases v <;> simp [demoSchedB]

/-- Stale pre-kernel memory filled with sentinel `99` (to verify Phase 4 overwrites padding). -/
def demoStale : Nat → Int := fun _ => 99

/-- `sorted_token_ids` produced by atomic order A (`[0, 1, 2, -1, 3, -1]`). -/
def demoSortedA : Nat → Int :=
  (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).2.2

/-- `sorted_token_ids` produced by atomic order B (`[1, 0, 2, -1, 3, -1]`). -/
def demoSortedB : Nat → Int :=
  (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedB demoSchedB).2.2

theorem demo_ntilesPad_eq : ntilesPad demoCfg demoTopkIds = 3 := by decide

theorem demo_mPad_eq : mPad demoCfg demoTopkIds = 6 := by decide

theorem demoSortedA_vals :
    demoSortedA 0 = 0 ∧ demoSortedA 1 = 1 ∧ demoSortedA 2 = 2 ∧
    demoSortedA 3 = -1 ∧ demoSortedA 4 = 3 ∧ demoSortedA 5 = -1 := by
  decide

theorem demoSortedB_vals :
    demoSortedB 0 = 1 ∧ demoSortedB 1 = 0 ∧ demoSortedB 2 = 2 ∧
    demoSortedB 3 = -1 ∧ demoSortedB 4 = 3 ∧ demoSortedB 5 = -1 := by
  decide

/-- The two atomic schedules genuinely produce **distinct** `sorted_token_ids` arrays! -/
theorem demoSortedA_ne_demoSortedB : demoSortedA ≠ demoSortedB := by
  intro h
  have h0 : demoSortedA 0 = demoSortedB 0 := congrFun h 0
  rw [demoSortedA_vals.1, demoSortedB_vals.1] at h0
  omega

/-- Non-trivial swizzle permutation rotating the 3 tiles: `tiled_m = [2, 0, 1]`
(expert 1's tile runs first, then expert 0's two tiles). -/
def demoSwizzlePerm : Equiv.Perm (Fin 3) where
  toFun := fun i => ⟨(i.val + 2) % 3, Nat.mod_lt _ (by decide)⟩
  invFun := fun i => ⟨(i.val + 1) % 3, Nat.mod_lt _ (by decide)⟩
  left_inv := fun i => by fin_cases i <;> decide
  right_inv := fun i => by fin_cases i <;> decide

/-- `tiled_m = [2, 0, 1]` written by `threadblock_swizzle_ag_moe_kernel`. -/
def demoTiledM : Nat → Int := fun pm =>
  if pm = 0 then 2 else if pm = 1 then 0 else if pm = 2 then 1 else 0

/-- `expert_ids = [1, 0, 0]` matching `demoTiledM` (`preExpertOfTile = [0, 0, 1]`). -/
def demoExpertIds : Nat → Int := fun pm =>
  if pm = 0 then 1 else 0

theorem demoPreExperts :
    preExpertOfTile demoCfg demoTopkIds 0 = 0 ∧
    preExpertOfTile demoCfg demoTopkIds 1 = 0 ∧
    preExpertOfTile demoCfg demoTopkIds 2 = 1 := by
  decide

theorem demoSwizzle_valid :
    SwizzlePerm (ntilesPad demoCfg demoTopkIds) (preExpertOfTile demoCfg demoTopkIds)
      demoTiledM demoExpertIds := by
  rw [demo_ntilesPad_eq]
  refine ⟨demoSwizzlePerm, ?_, ?_⟩
  · intro pm hpm
    interval_cases pm <;> simp [demoTiledM, demoSwizzlePerm]
  · intro pm hpm
    interval_cases pm <;> simp [demoExpertIds, demoSwizzlePerm, demoPreExperts]

/-- Concrete consumer shape (`K = 1, BLOCK_SIZE_K = 1`) matching `demoCfg`. -/
def demoShape : Shape := demoCfg.toShape 1 1 (by decide)

/-- Concrete memory for `demoCfg` parameterized by the `sorted_token_ids` table:
- `a[t]` = `(t + 2)` in FP16 (`2, 3, 4, 5` — exact small integers in FP16!),
- `b[0]` = `1` (expert 0 weight = 1, exact in FP16), `b[1]` = `2` (expert 1 weight = 2, exact in FP16),
- `tiled_m = [2, 0, 1]`, `expert_ids = [1, 0, 0]`, `ntiles_pad[0] = 3`. -/
def demoMem (sortedTbl : Nat → Int) (r : RegionName) (o : Nat) : MemCell :=
  if r = ⟨"a"⟩ then MemCell.of .fp16 (some ((o : ℝ) + 2))
  else if r = ⟨"b"⟩ then MemCell.of .fp16 (some (if o = 0 then 1 else 2))
  else if r = tiledR then MemCell.of .int (demoTiledM o)
  else if r = sortedR then MemCell.of .int (sortedTbl o)
  else if r = expertsR then MemCell.of .int (demoExpertIds o)
  else if r = ntilesR then MemCell.of .int (if o = 0 then 3 else 0)
  else MemCell.real 0

/-- Concrete `BlockState` with grid size `num_block_m * cdiv(1, 1) = 3`. -/
def demoState (sortedTbl : Nat → Int) : BlockState :=
  { (default : BlockState) with mem := demoMem sortedTbl, numPids := fun _ => 3 }

private theorem tbl_demoState_sorted (s : Nat → Int) : tbl (demoState s) sortedR = s := by
  funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, demoState, demoMem,
    sortedR, tiledR]

private theorem tbl_demoState_tiled (s : Nat → Int) : tbl (demoState s) tiledR = demoTiledM := by
  funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, demoState, demoMem, tiledR]

private theorem tbl_demoState_experts (s : Nat → Int) : tbl (demoState s) expertsR = demoExpertIds := by
  funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, demoState, demoMem,
    expertsR, tiledR, sortedR]

private theorem tbl_demoState_ntiles (s : Nat → Int) : tbl (demoState s) ntilesR 0 = 3 := by
  simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, demoState, demoMem,
    ntilesR, expertsR, tiledR, sortedR]

private theorem memVal_demoState_a (s : Nat → Int) (o : Nat) :
    memVal (demoState s) ⟨"a"⟩ o = (o : ℝ) + 2 := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, demoState, demoMem]; rfl

private theorem memVal_demoState_b (s : Nat → Int) (o : Nat) :
    memVal (demoState s) ⟨"b"⟩ o = if o = 0 then 1 else 2 := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, demoState, demoMem]; rfl

/-- **Non-vacuous concrete instance**: on `demoCfg` (`M = 4`, 2 ranks, 2 experts, `BM = 2`,
`ntiles_pad = num_block_m = 3`, non-trivial swizzle `tiled_m = [2, 0, 1]`):
- Atomic schedules `demoSchedA` and `demoSchedB` produce **provably distinct** `sorted_token_ids`
  arrays (`demoSortedA 0 = 0 ≠ 1 = demoSortedB 0`).
- BOTH satisfy `RoutingTables`.
- BOTH consumer launches are DRF and complete, and EVERY complete run of BOTH launches stores the
  **exact same** FP16 values `c[0] = 2, c[1] = 3, c[2] = 4, c[3] = 10` (expert 0 multiplies
  tokens 2, 3, 4 by 1; expert 1 multiplies token 5 by 2)! -/
theorem demo_two_atomic_orders_distinct_tables_same_output
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    demoSortedA ≠ demoSortedB ∧
    RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM demoSortedA demoExpertIds demoTopkIds ∧
    RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM demoSortedB demoExpertIds demoTopkIds ∧
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 demoShape.bk 1
      demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0 (3 * ((1 + 1 - 1) / 1)) symm reach w
    (DRF l (DistState.single (demoState demoSortedA)) ∧
      Completes l (DistState.single (demoState demoSortedA)) ∧
      DRF l (DistState.single (demoState demoSortedB)) ∧
      Completes l (DistState.single (demoState demoSortedB)) ∧
      (∀ sA fA, Run l (l.initial (DistState.single (demoState demoSortedA))) sA fA → Complete fA →
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = MemCell.of .fp16 (some 4) ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = MemCell.of .fp16 (some 10)) ∧
      (∀ sB fB, Run l (l.initial (DistState.single (demoState demoSortedB))) sB fB → Complete fB →
        fB.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        fB.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) ∧
        fB.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = MemCell.of .fp16 (some 4) ∧
        fB.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = MemCell.of .fp16 (some 10))) := by
  have hrtA : RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM demoSortedA demoExpertIds demoTopkIds := by
    rw [← demo_ntilesPad_eq]
    exact calcSortedGatherIndex_swizzle_discharges_routingTables demoCfg demoTopkIds demoStale
      demoSchedA demoSchedA demoTiledM demoExpertIds demoTopkIds_valid demoSchedA_isAtomic
      demoSchedA_isAtomic demoSwizzle_valid
  have hrtB : RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM demoSortedB demoExpertIds demoTopkIds := by
    rw [← demo_ntilesPad_eq]
    exact calcSortedGatherIndex_swizzle_discharges_routingTables demoCfg demoTopkIds demoStale
      demoSchedB demoSchedB demoTiledM demoExpertIds demoTopkIds_valid demoSchedB_isAtomic
      demoSchedB_isAtomic demoSwizzle_valid
  refine ⟨demoSortedA_ne_demoSortedB, hrtA, hrtB, ?_⟩
  intro l
  have hrun : ∀ (sched : List (Fin demoCfg.M)) (hs : IsAtomicSchedule demoCfg.M sched),
      let sortedTbl := (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale sched sched).2.2
      DRF l (DistState.single (demoState sortedTbl)) ∧
      Completes l (DistState.single (demoState sortedTbl)) ∧
      (∀ s f, Run l (l.initial (DistState.single (demoState sortedTbl))) s f → Complete f →
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) ∧
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = MemCell.of .fp16 (some 4) ∧
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = MemCell.of .fp16 (some 10)) := by
    intro sched hs sortedTbl
    have hv : ∀ p, ((DistState.single (demoState sortedTbl)).view (gridAgent 0 p)).mem =
        (demoState sortedTbl).mem := view_single_mem (demoState sortedTbl)
    have htbl : tbl ((DistState.single (demoState sortedTbl)).view (gridAgent 0 0)) =
        tbl (demoState sortedTbl) := tbl_congr (hv 0)
    let x : RankTensor demoCfg.tpSize (Fin demoCfg.rows × Fin 1) :=
      fun q ik => bufOf (demoState sortedTbl) ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
    let pe0' : Fin demoCfg.tpSize := ⟨0, by decide⟩
    obtain ⟨-, hDRF, -, hImpl, -, hComp⟩ :=
      routing_to_consumer_launch (DistState.single (demoState sortedTbl)) 0 demoCfg 1 1 Nat.one_pos
        ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1
        demoTopkIds demoStale sched sched x pe0' symm reach w
        demoTopkIds_valid hs hs
        (by rw [htbl, tbl_demoState_sorted])
        (by rw [htbl, tbl_demoState_tiled, tbl_demoState_experts]; exact demoSwizzle_valid)
        (by rw [htbl, tbl_demoState_ntiles, demo_ntilesPad_eq]; rfl)
        ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
        ⟨by
          intro r hr
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
          rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
         by decide⟩
        (fun _ _ => by change 3 = demoCfg.numBlockM * ((1 + 1 - 1) / 1); decide)
        (by rw [bufOf_congr (hv 0)]; exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0' _)
        gsrc
    refine ⟨hDRF, hComp, fun s f hrf hdf => ?_⟩
    have hcell := (hImpl.2 s f hrf hdf).1
    have hval : ∀ t : Fin (demoCfg.toShape 1 1 Nat.one_pos).M,
        expected (demoCfg.toShape 1 1 Nat.one_pos) x pe0'
        (wOf ((DistState.single (demoState sortedTbl)).view (gridAgent 0 0)) ⟨"b"⟩ 1 1 1)
        demoTopkIds t 0 = ((t.val : ℝ) + 2) * (if demoTopkIds t.val = 0 then 1 else 2) := by
      intro t
      rw [wOf_congr (hv 0), expected, gemmSum]
      simp only [show (demoCfg.toShape 1 1 Nat.one_pos).K = 1 from rfl, Finset.range_one,
        Finset.sum_singleton, dif_pos Nat.one_pos]
      have hg : allGather x pe0' ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t, ⟨0, Nat.one_pos⟩) =
          bufOf (demoState sortedTbl) ⟨"a"⟩ 1 1
            ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t).val 0 :=
        (gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0'
          (bufOf (demoState sortedTbl) ⟨"a"⟩ 1 1)
          ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t) ⟨0, Nat.one_pos⟩).symm
      refine congrArg₂ (· * ·) (hg.trans ?_) ?_
      · simp [bufOf, memVal_demoState_a, Shape.tokenRow, RoutingConfig.toShape, demoCfg]
      · simp [wOf, memVal_demoState_b]
    refine ⟨?_, ?_, ?_, ?_⟩
    · have := hcell ⟨0, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
    · have := hcell ⟨1, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
    · have := hcell ⟨2, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
    · have := hcell ⟨3, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
  obtain ⟨hDA, hCA, hOA⟩ := hrun demoSchedA demoSchedA_isAtomic
  obtain ⟨hDB, hCB, hOB⟩ := hrun demoSchedB demoSchedB_isAtomic
  exact ⟨hDA, hCA, hDB, hCB, hOA, hOB⟩

#axiomsClean demo_two_atomic_orders_distinct_tables_same_output

/--
info: Trust assumptions used by demo_two_atomic_orders_distinct_tables_same_output:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_two_atomic_orders_distinct_tables_same_output

/-! ## Section 8: Must-fail negative theorems -/

/-- **Histogram-schedule dependence witness**: replacing `schedHist` by the empty list `[]`
genuinely changes `runCalcSortedGatherIndex`'s `M_pad` (`0 ≠ 6`) and `sorted_pad_gather_index`
(`sorted[0] = 3 ≠ 0`), and the resulting table fails `RoutingTables` (slot `0` is overwritten). -/
theorem empty_hist_schedule_breaks_output :
    let outBad := runCalcSortedGatherIndex demoCfg demoTopkIds demoStale [] demoSchedA
    outBad.2.1 = 0 ∧
    outBad.2.2 0 = 3 ∧
    outBad.2.1 ≠ (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).2.1 ∧
    outBad.2.2 ≠ demoSortedA ∧
    ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM outBad.2.2 demoExpertIds demoTopkIds := by
  intro outBad
  have hmp : outBad.2.1 = 0 := by decide
  have hs0 : outBad.2.2 0 = 3 := by decide
  have hmp_ok : (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).2.1 = 6 := by
    decide
  have hne_s : outBad.2.2 ≠ demoSortedA := by
    intro h
    have h0 := congrFun h 0
    rw [hs0, demoSortedA_vals.1] at h0
    omega
  refine ⟨hmp, hs0, by omega, hne_s, ?_⟩
  intro hrt
  obtain ⟨⟨pm, i⟩, ⟨hpm, hi, hval⟩, -⟩ := hrt.cover 0 (by decide)
  have hpm3 : pm < 3 := hpm
  have hi2 : i < 2 := hi
  have hvals : outBad.2.2 0 = 3 ∧ outBad.2.2 1 = 1 ∧ outBad.2.2 2 = 99 ∧
      outBad.2.2 3 = 99 ∧ outBad.2.2 4 = 99 ∧ outBad.2.2 5 = 99 := by decide
  interval_cases pm <;> interval_cases i <;>
    simp [demoCfg, demoTiledM, hvals.1, hvals.2.1, hvals.2.2.1, hvals.2.2.2.1,
      hvals.2.2.2.2.1, hvals.2.2.2.2.2] at hval

#axiomsClean empty_hist_schedule_breaks_output

/--
info: Trust assumptions used by empty_hist_schedule_breaks_output:
  none
-/
#guard_msgs in
#print_trust_assumptions empty_hist_schedule_breaks_output

/-- **Must-fail negative 1 (omitted `0xffffffff` padding)**: if Phase 4's `0xffffffff` fill is
omitted and stale `0` remains in padding lane 1 of tile 1 (`sorted[3] = 0`), then `RoutingTables`
FAILS because slot `0` appears in two distinct running lanes (`(pm=1, lane=0)` and `(pm=2, lane=1)`),
violating `RoutingTables.cover` uniqueness (and breaking consumer DRF). -/
theorem omit_padding_fails_routingTables :
    let sortedNoPad : Nat → Int := fun o => if o = 3 then 0 else demoSortedA o
    ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM sortedNoPad demoExpertIds demoTopkIds := by
  intro sortedNoPad hrt
  obtain ⟨p, -, huniq⟩ := hrt.cover 0 (by decide)
  have h1 : (1, 0) = p := huniq (1, 0) ⟨by decide, by decide, by
    change sortedNoPad ((demoTiledM 1).toNat * 2 + 0) = 0
    have : demoTiledM 1 = 0 := by decide
    rw [this]; simp [sortedNoPad, demoSortedA_vals.1]⟩
  have h2 : (2, 1) = p := huniq (2, 1) ⟨by decide, by decide, by
    change sortedNoPad ((demoTiledM 2).toNat * 2 + 1) = 0
    have : demoTiledM 2 = 1 := by decide
    rw [this]; simp [sortedNoPad]⟩
  have h12 : (1, 0) = (2, 1) := h1.trans h2.symm
  cases h12

/-- **Must-fail negative 2 (non-atomic duplicate slot write)**: if a non-atomic increment hands
the same slot index `0` to both token `0` and token `1` in bucket `(rank=0, expert=0)` (so token `1`
overwrites token `0`, leaving `sorted[0] = 1` and `sorted[1] = -1`), then `RoutingTables` FAILS
because slot `0` is lost from all running tiles, violating `RoutingTables.cover`. -/
theorem duplicate_slot_fails_routingTables :
    let sortedDup : Nat → Int := fun o => if o = 0 then 1 else if o = 1 then -1 else demoSortedA o
    ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM sortedDup demoExpertIds demoTopkIds := by
  intro sortedDup hrt
  obtain ⟨⟨pm, i⟩, ⟨hpm, hi, hval⟩, -⟩ := hrt.cover 0 (by decide)
  have hpm3 : pm < 3 := hpm
  have hi2 : i < 2 := hi
  interval_cases pm <;> interval_cases i <;>
    simp [demoCfg, demoTiledM, sortedDup, demoSortedA_vals.2.1, demoSortedA_vals.2.2.1,
      demoSortedA_vals.2.2.2.1, demoSortedA_vals.2.2.2.2.1, demoSortedA_vals.2.2.2.2.2] at hval

/-- **Must-fail negative 3 (swizzle/expert mismatch)**: if `tiled_m = [2, 0, 1]` permutes tiles
without permuting `expert_ids` (`[0, 0, 1]` instead of `[1, 0, 0]`), then `RoutingTables` FAILS
because tile `pm = 0` carries slot `3` (`topkIds 3 = 1 ≠ 0 = badExpertIds 0`), violating
`RoutingTables.expert`. -/
theorem unswizzled_experts_fails_routingTables :
    let badExpertIds : Nat → Int := fun pm => if pm = 2 then 1 else 0
    ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoTiledM demoSortedA badExpertIds demoTopkIds := by
  intro badExpertIds hrt
  have hexp := hrt.expert 0 (by decide) 0 (by decide) 3 (by decide) (by
    have ht : demoTiledM 0 = 2 := by decide
    rw [ht]; simpa using demoSortedA_vals.2.2.2.2.1)
  have h1 : demoTopkIds 3 = 1 := rfl
  have h0 : (badExpertIds 0).toNat = 0 := by decide
  omega

#axiomsClean omit_padding_fails_routingTables
#axiomsClean duplicate_slot_fails_routingTables
#axiomsClean unswizzled_experts_fails_routingTables

/--
info: Trust assumptions used by omit_padding_fails_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions omit_padding_fails_routingTables

/--
info: Trust assumptions used by duplicate_slot_fails_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions duplicate_slot_fails_routingTables

/--
info: Trust assumptions used by unswizzled_experts_fails_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions unswizzled_experts_fails_routingTables

end VeriTile.Bench.MoeAGGroupGemm.Routing
