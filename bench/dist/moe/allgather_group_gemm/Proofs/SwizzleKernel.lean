import bench.dist.moe.allgather_group_gemm.SwizzleSources
import bench.dist.moe.allgather_group_gemm.Proofs.RoutingKernels
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D6 Swizzle Kernel behind `SwizzlePerm` and `ntiles_pad` (#1446, Part 2)

Proves Part 2 of ticket #1446 on a hand-written functional model of the vendored
`threadblock_swizzle_ag_moe_kernel` (`threadblock_swizzle_ag_moe_triton.py:43-219`, vendored
unmodified from `ByteDance-Seed/Triton-distributed@7908e4ea`, launched at
`allgather_group_gemm_fixed.py:238-259`), discharging `SwizzlePerm` and `ntiles_pad` (`hntp`)
directly into D6's `RoutingTables` and **beside** signed `Consumer.consumer_launch` and
`Consumer.consumer_barrier_launch` without modifying any signed or frozen file:

1. **Exact helper arithmetic (`bisect_right_kernel`, `bisect_right_with_offset_kernel`,
   `local_segment_to_local_stage`, `segment_to_stage`, `get_tile_stage`)**:
   - `bisectRight_prefixSum`: models `common_ops.bisect_right_kernel` (L323–336) and proves that
     on any monotone inclusive prefix sum `acc i = start (i + 1)` and any `v < start N`, it returns
     the unique `idx < N` with `start idx ≤ v < start (idx + 1)`.
   - `segmentToStageInt_bounds` & `getTileStage_bounds`: models `local_segment_to_local_stage` and
     `segment_to_stage` under Triton's truncating remainder `Int.tmod` (and proves the exact same
     bound for multi-node `LOCAL_TP_SIZE ∣ TP_SIZE` as well as intra-node), showing every active
     tile satisfies `stage < TP_SIZE` and `segment_start ≤ segment_end < TP_SIZE`.
2. **Order-independent relaxed `atomic_add` swizzle model (`runThreadblockSwizzle`)**:
   - Phase C (`runStageHistPhase`) executes the per-(expert, stage) relaxed GPU `tl.atomic_add`
     (upstream L183) in **arbitrary** schedule order `schedSwiz : List (Fin ntiles)`
     (`IsAtomicSchedule ntiles schedSwiz`).
   - `threadblockSwizzle_discharges_swizzlePerm`: for every `ValidTopkIds`, every `rank < TP_SIZE`,
     every `0 < LOCAL_TP_SIZE ∣ TP_SIZE`, every `NTILES_NEXT_POW_OF_2 ≥ ntilesPad`, every stale
     output memory, and **every** atomic schedule `schedSwiz`, `runThreadblockSwizzle` computes
     `out.ntiles = ntilesPad cfg topkIds ≤ cfg.numBlockM` and discharges
     `SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds) out.tiledM out.expertIds`
     (plus `segment_start ≤ segment_end < TP_SIZE` and in-expert permutation preservation), with
     zero extra trust assumptions (`#print_trust_assumptions`: `none`).
3. **Quoted-source structural correspondence (`SwizzleSources.lean`)**:
   - `setupLoadTwoByTwo_structure`, `tileIndexPhase_structure`, `stageHistZeroTwoByTwo_structure`,
     `stageHistAtomicPhase_structure`, and `swizzleScatterPhase_structure`: check by `rfl` the
     lowered `ComputeKernel` / `Node.site` shapes of the quoted phases in `SwizzleSources.lean`
     (relaxed GPU `atomic_add` returning `off_in_expert_in_stage`, `__syncthreads()` barriers,
     and the 4 output stores).
4. **End-to-end Part 1 + Part 2 composition (ZERO `SwizzlePerm` premise)**:
   - `routing_swizzle_discharges_routingTables`: composes Part 1 (`runCalcSortedGatherIndex`, any
     `(schedHist, schedScatter)`) feeding `ntokens_by_rank_by_expert` directly into Part 2
     (`runThreadblockSwizzle`, any `schedSwiz`) to discharge `RoutingTables` with
     `ntilesPad = swizOut.ntiles` and **no `SwizzlePerm` hypothesis** (`#print_trust_assumptions`:
     `none`).
   - `routing_swizzle_to_consumer_launch`, `routing_swizzle_to_consumer_barrier_launch`, and
     `swizzle_atomic_order_independent_consumer_output`: sit **beside** signed
     `Consumer.consumer_launch` and `Consumer.consumer_barrier_launch`, carrying **no
     `SwizzlePerm` premise** and taking `ntiles_pad` directly from `swizOut.ntiles`
     (`#print_trust_assumptions`: ONLY A20 `d6_fixed_allgather_gathered`).
5. **Non-vacuous concrete multi-rank / multi-expert / multi-node instances & must-fail negatives**:
   - `demo_swizzle_consumer_launch_values` & `demo_swizzle_barrier_launch_values`: concrete `demoCfg`
     (`M = 4`, 2 ranks, 2 experts, `BM = 2`, `rank = 1`) where `runThreadblockSwizzle` produces
     non-identity `tiled_m = [1, 0, 2]`, `ntiles = 3`, and exact FP16 readback `[2, 3, 4, 10]`.
   - `swizzle_two_atomic_orders_distinct_tiledM_same_output`: concrete 2-rank, 2-expert `M = 6`
     instance where two distinct swizzle `atomic_add` schedules produce **provably distinct**
     non-identity `tiled_m` arrays (`[1, 2, 0, 3]` vs `[2, 1, 0, 3]`) that both discharge
     `SwizzlePerm` and `RoutingTables` and produce identical consumer output `[2, 3, 4, 5, 6, 14]`.
   - `swizzle_multinode_discharge`: concrete 2-node (`TP = 4, LOCAL_TP = 2`) multi-expert instance.
   - Four must-fail negative controls (`truncated_ntiles_pow2_fails`,
     `non_atomic_stage_collision_fails`, `missing_stage_zero_init_fails`,
     `wrong_ntiles_out_fails_routingTables`), each refuting `SwizzlePerm` / `RoutingTables` with
     `#print_trust_assumptions`: `none`.

### Boundaries
1. **Hand-written functional model**: the proofs are about `runThreadblockSwizzle`; the quoted
   phases in `SwizzleSources.lean` are linked to it only by `check_sources.py` AST comparison and
   the `*_structure` node-shape theorems (there is no Lean semantic theorem connecting the quoted
   `Body`s to `runThreadblockSwizzle`).
2. **Unquoted phases (no front-end change)**: upstream L137 (`tid(0)`), L151–160 (`.T` / int32
   `tl.cumsum` / `tl.sum`), L168–178 (`bisect_right_with_offset_kernel` / `get_tile_stage`),
   L188–197 (int32 `tl.cumsum`), and L212–216 (`tid(0)` thread-0 store of `ntiles_ptr` and
   `DEBUG` print) are modelled functionally rather than quoted.
3. **Specialized 2×2 quotations**: `setupLoadTwoByTwo` and `stageHistZeroTwoByTwo` are quoted at
   `N_EXPERTS = 2, TP_SIZE = 2`.
4. **Natural-number / unbounded-integer arithmetic**: counts, prefix sums, and offsets are in
   `Nat`/`Int`, not two's-complement `int32` (overflow is outside the model).
5. **Cross-phase barriers and stream handoff**: cross-phase `__syncthreads()` ordering and the
   same-stream GPU memory handoff from Part 1 → Part 2 → consumer (`hsorted_mem`, `htiled_mem`,
   `hexperts_mem`, `hntp_mem`) are modelled as functional composition / memory equality premises. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Swizzle
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing
open VeriTile.Bench.T04.Proofs.QuantFinalMemory

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## Section 1: Exact helper models (`bisect_right`, `segment_to_stage`, `get_tile_stage`) -/

/-- Exact loop of `common_ops.bisect_right_kernel` (`common_ops.py:327-334`):
returns `-1` while no `i < n` has `arr i > v`, otherwise returns the smallest `i < n` with
`arr i > v`. -/
def bisectRightLoop (arr : Nat → Nat) (v : Nat) : Nat → Int
  | 0 => -1
  | n + 1 =>
    let idx := bisectRightLoop arr v n
    if idx ≥ 0 then idx else if arr n > v then (n : Int) else -1

/-- `common_ops.bisect_right_kernel` (`common_ops.py:323-336`):
first `i < N` with `arr i > v`, or `N` if none. -/
def bisectRight (arr : Nat → Nat) (v N : Nat) : Nat :=
  let idx := bisectRightLoop arr v N
  if idx = -1 then N else idx.toNat

private theorem bisectRightLoop_spec (arr : Nat → Nat) (v : Nat) :
    ∀ n,
      (bisectRightLoop arr v n = -1 ∧ ∀ i < n, arr i ≤ v) ∨
      (∃ e < n, bisectRightLoop arr v n = (e : Int) ∧ arr e > v ∧ ∀ i < e, arr i ≤ v) := by
  intro n
  induction n with
  | zero =>
    left
    exact ⟨rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
  | succ k ih =>
    unfold bisectRightLoop
    rcases ih with ⟨hneg, hle⟩ | ⟨e, he, heq, hgt, hle⟩
    · rw [hneg]
      simp only [show ¬ ((-1 : Int) ≥ 0) by omega, ↓reduceIte]
      by_cases hgt : arr k > v
      · rw [if_pos hgt]
        right
        exact ⟨k, Nat.lt_succ_self k, rfl, hgt, hle⟩
      · rw [if_neg hgt]
        left
        refine ⟨rfl, fun i hi => ?_⟩
        rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hlt | rfl
        · exact hle i hlt
        · omega
    · rw [heq]
      have hge : (e : Int) ≥ 0 := Int.natCast_nonneg e
      rw [if_pos hge]
      right
      exact ⟨e, Nat.lt_succ_of_lt he, rfl, hgt, hle⟩

/-- On any inclusive prefix sum `acc i = start (i + 1)` with `start 0 = 0`,
`bisectRight acc v N` finds the unique `idx < N` with `start idx ≤ v < start (idx + 1)` whenever
`v < start N`. -/
theorem bisectRight_prefixSum (start acc : Nat → Nat) (N v : Nat)
    (h0 : start 0 = 0)
    (hacc : ∀ i, acc i = start (i + 1))
    (hv : v < start N) :
    let idx := bisectRight acc v N
    idx < N ∧ start idx ≤ v ∧ v < start (idx + 1) := by
  dsimp only
  unfold bisectRight
  rcases bisectRightLoop_spec acc v N with ⟨hneg, hle⟩ | ⟨e, he, heq, hgt, hle⟩
  · exfalso
    cases N with
    | zero => omega
    | succ m =>
      have hm := hle m (Nat.lt_succ_self m)
      rw [hacc] at hm
      omega
  · rw [heq, if_neg (by omega), Int.toNat_natCast]
    refine ⟨he, ?_, ?_⟩
    · cases e with
      | zero => omega
      | succ k =>
        have hk := hle k (Nat.lt_succ_self k)
        rw [hacc] at hk
        exact hk
    · rw [hacc] at hgt
      exact hgt

/-- `bisectRight` is monotone in the search target `v` on any array `arr`. -/
theorem bisectRight_mono (arr : Nat → Nat) (N : Nat) {v₁ v₂ : Nat} (hv : v₁ ≤ v₂) :
    bisectRight arr v₁ N ≤ bisectRight arr v₂ N := by
  unfold bisectRight
  rcases bisectRightLoop_spec arr v₁ N with ⟨h1, hle1⟩ | ⟨e₁, he₁, heq1, hgt1, hle1⟩
  · rcases bisectRightLoop_spec arr v₂ N with ⟨h2, _⟩ | ⟨e₂, he₂, _, hgt2, _⟩
    · rw [h1, h2]
    · exfalso; have := hle1 e₂ he₂; omega
  · rw [heq1, if_neg (by omega), Int.toNat_natCast]
    rcases bisectRightLoop_spec arr v₂ N with ⟨h2, _⟩ | ⟨e₂, he₂, heq2, hgt2, hle2⟩
    · rw [h2, if_pos rfl]; exact Nat.le_of_lt he₁
    · rw [heq2, if_neg (by omega), Int.toNat_natCast]
      by_contra hlt
      have he2_lt : e₂ < e₁ := by omega
      have := hle1 e₂ he2_lt
      omega

/-- `bisect_right_with_offset_kernel` (`threadblock_swizzle_ag_moe_triton.py:81-92`):
returns `(index, off, values - off)`. -/
def bisectRightWithOffset (arr : Nat → Nat) (v N : Nat) : Nat × Nat × Nat :=
  let idx := bisectRight arr v N
  let off := if idx = 0 then 0 else arr (idx - 1)
  (idx, off, v - off)

theorem bisectRightWithOffset_prefixSum (start acc : Nat → Nat) (N v : Nat)
    (h0 : start 0 = 0)
    (hacc : ∀ i, acc i = start (i + 1))
    (hv : v < start N) :
    let res := bisectRightWithOffset acc v N
    res.1 < N ∧ res.2.1 = start res.1 ∧
    start res.1 ≤ v ∧ v < start (res.1 + 1) ∧
    res.2.2 = v - start res.1 := by
  have h := bisectRight_prefixSum start acc N v h0 hacc hv
  dsimp only at h
  unfold bisectRightWithOffset
  dsimp only
  have hoff : (if bisectRight acc v N = 0 then 0 else acc (bisectRight acc v N - 1)) =
      start (bisectRight acc v N) := by
    cases hidx : bisectRight acc v N with
    | zero => simp [h0]
    | succ k => simp [hacc]
  rw [hoff]
  exact ⟨h.1, rfl, h.2.1, h.2.2, rfl⟩

/-- `local_segment_to_local_stage` (`threadblock_swizzle_ag_moe_triton.py:40-42`) under Triton's
truncating `%` (`Int.tmod`). -/
def localSegmentToLocalStage (segment rank localTpSize : Nat) : Int :=
  Int.tmod ((segment : Int) - (rank : Int) + (localTpSize : Int)) (localTpSize : Int)

/-- `segment_to_stage` (`threadblock_swizzle_ag_moe_triton.py:45-51`) in signed integer arithmetic
matching Triton's `//` and `%` (`Int.tmod`). -/
def segmentToStageInt (segment rank tpSize localTpSize : Nat) : Int :=
  let nnodes := tpSize / localTpSize
  let snode := segment / localTpSize
  let node := rank / localTpSize
  let offNode := Int.tmod ((snode : Int) - (node : Int) + (nnodes : Int)) (nnodes : Int)
  offNode * (localTpSize : Int) + localSegmentToLocalStage segment rank localTpSize

/-- `segment_to_stage` as a `Nat`. -/
def segmentToStage (segment rank tpSize localTpSize : Nat) : Nat :=
  (segmentToStageInt segment rank tpSize localTpSize).toNat

private theorem int_tmod_abs_lt {a : Int} {b : Nat} (hb : 0 < b) :
    -((b : Int) - 1) ≤ Int.tmod a (b : Int) ∧ Int.tmod a (b : Int) ≤ (b : Int) - 1 := by
  have hnat : (Int.tmod a (b : Int)).natAbs < b := by
    have h1 : (Int.tmod a (b : Int)).natAbs = a.natAbs % b := by
      simp [Int.natAbs_tmod]
    rw [h1]
    exact Nat.mod_lt _ hb
  omega

private theorem segmentToStageInt_bounds_aux (segment rank tpSize localTpSize nnodes snode node : Nat)
    (hposL : 0 < localTpSize) (hposN : 0 < nnodes) (hmul : nnodes * localTpSize = tpSize)
    (hsnode_lt : snode < nnodes) (hnode_lt : node < nnodes)
    (hseg_eq : segment = localTpSize * snode + segment % localTpSize)
    (hrank_eq : rank = localTpSize * node + rank % localTpSize) :
    let offNode := Int.tmod ((snode : Int) - (node : Int) + (nnodes : Int)) (nnodes : Int)
    let val := offNode * (localTpSize : Int) +
      Int.tmod ((segment : Int) - (rank : Int) + (localTpSize : Int)) (localTpSize : Int)
    0 ≤ val ∧ val < (tpSize : Int) := by
  dsimp only
  have hoff_eq : Int.tmod ((snode : Int) - (node : Int) + (nnodes : Int)) (nnodes : Int) =
      (((snode + nnodes - node) % nnodes : Nat) : Int) := by
    have h1 : (snode : Int) - (node : Int) + (nnodes : Int) = ((snode + nnodes - node : Nat) : Int) := by
      omega
    rw [h1, ← Int.ofNat_tmod]
  rw [hoff_eq]
  set offN := (snode + nnodes - node) % nnodes with hoffN_def
  have hoffN_lt : offN < nnodes := Nat.mod_lt _ hposN
  by_cases hsame : snode = node
  · have hoff0 : offN = 0 := by
      rw [hoffN_def, hsame, Nat.add_sub_cancel_left, Nat.mod_self]
    have hseg_mod := Nat.mod_lt segment hposL
    have hrank_mod := Nat.mod_lt rank hposL
    have hloc_pos : (segment : Int) - (rank : Int) + (localTpSize : Int) =
        ((segment % localTpSize + localTpSize - rank % localTpSize : Nat) : Int) := by
      rw [hsame] at hseg_eq
      omega
    rw [hoff0, hloc_pos, ← Int.ofNat_tmod]
    have hmod_lt : (segment % localTpSize + localTpSize - rank % localTpSize) % localTpSize < localTpSize :=
      Nat.mod_lt _ hposL
    have hle_tp : localTpSize ≤ tpSize := by
      have : 1 * localTpSize ≤ nnodes * localTpSize := Nat.mul_le_mul_right localTpSize hposN
      omega
    omega
  · have hoff_pos : 1 ≤ offN := by
      rw [hoffN_def]
      by_cases hlt : snode < node
      · have hlt' : snode + nnodes - node < nnodes := by omega
        rw [Nat.mod_eq_of_lt hlt']
        omega
      · have hsub : snode + nnodes - node = (snode - node) + nnodes := by omega
        rw [hsub, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
        omega
    obtain ⟨htmod_lo, htmod_hi⟩ :=
      int_tmod_abs_lt (a := (segment : Int) - (rank : Int) + (localTpSize : Int)) hposL
    have hmul_lo : (localTpSize : Int) ≤ (offN : Int) * (localTpSize : Int) := by
      have h1 : localTpSize ≤ offN * localTpSize := by
        simpa [Nat.one_mul] using Nat.mul_le_mul_right localTpSize hoff_pos
      exact_mod_cast h1
    have hmul_hi : (offN : Int) * (localTpSize : Int) ≤ ((nnodes - 1 : Nat) : Int) * (localTpSize : Int) := by
      have h1 : offN * localTpSize ≤ (nnodes - 1) * localTpSize :=
        Nat.mul_le_mul_right localTpSize (by omega)
      exact_mod_cast h1
    have hnn_mul : ((nnodes - 1 : Nat) : Int) * (localTpSize : Int) + (localTpSize : Int) = (tpSize : Int) := by
      have : (nnodes - 1) * localTpSize + localTpSize = tpSize := by
        calc (nnodes - 1) * localTpSize + localTpSize
            = (nnodes - 1 + 1) * localTpSize := by ring
          _ = nnodes * localTpSize := by rw [Nat.sub_add_cancel hposN]
          _ = tpSize := hmul
      exact_mod_cast this
    omega

/-- Even under C/Triton truncating remainder (`Int.tmod`) on multi-node layouts
(`0 < localTpSize`, `localTpSize ∣ tpSize`), `segmentToStageInt` ALWAYS lands in `[0, tpSize)`. -/
theorem segmentToStageInt_bounds (segment rank tpSize localTpSize : Nat)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ tpSize)
    (hseg : segment < tpSize) (hrank : rank < tpSize) :
    0 ≤ segmentToStageInt segment rank tpSize localTpSize ∧
    segmentToStageInt segment rank tpSize localTpSize < (tpSize : Int) := by
  have hmul : (tpSize / localTpSize) * localTpSize = tpSize := Nat.div_mul_cancel hdvd
  have hposN : 0 < tpSize / localTpSize := by
    rcases Nat.eq_zero_or_pos (tpSize / localTpSize) with h0 | hpos
    · rw [h0, Nat.zero_mul] at hmul; omega
    · exact hpos
  have hsnode_lt : segment / localTpSize < tpSize / localTpSize := by
    rw [Nat.div_lt_iff_lt_mul hposL, hmul]; exact hseg
  have hnode_lt : rank / localTpSize < tpSize / localTpSize := by
    rw [Nat.div_lt_iff_lt_mul hposL, hmul]; exact hrank
  have hseg_eq : segment = localTpSize * (segment / localTpSize) + segment % localTpSize :=
    (Nat.div_add_mod segment localTpSize).symm
  have hrank_eq : rank = localTpSize * (rank / localTpSize) + rank % localTpSize :=
    (Nat.div_add_mod rank localTpSize).symm
  exact segmentToStageInt_bounds_aux segment rank tpSize localTpSize
    (tpSize / localTpSize) (segment / localTpSize) (rank / localTpSize)
    hposL hposN hmul hsnode_lt hnode_lt hseg_eq hrank_eq

theorem segmentToStage_lt (segment rank tpSize localTpSize : Nat)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ tpSize)
    (hseg : segment < tpSize) (hrank : rank < tpSize) :
    segmentToStage segment rank tpSize localTpSize < tpSize := by
  unfold segmentToStage
  have h := segmentToStageInt_bounds segment rank tpSize localTpSize hposL hdvd hseg hrank
  omega

/-- `get_tile_stage` (`threadblock_swizzle_ag_moe_triton.py:55-77`):
returns `(stage, segment_start, segment_end)` for local tile index `tiledM` within an expert. -/
def getTileStage (tiledM rank tpSize localTpSize blockSizeM : Nat)
    (ntokensByRankAcc : Nat → Nat) : Nat × Nat × Nat :=
  let ntokensThisExpert := ntokensByRankAcc (tpSize - 1)
  let globalMStart := if rank = 0 then 0 else ntokensByRankAcc (rank - 1)
  let globalTiledMStart := Routing.cdiv globalMStart blockSizeM
  let mStart := tiledM * blockSizeM
  let mEnd := min (mStart + blockSizeM) ntokensThisExpert - 1
  let segStart := bisectRight ntokensByRankAcc mStart tpSize
  let segEnd := bisectRight ntokensByRankAcc mEnd tpSize
  let st0 := segmentToStage segEnd rank tpSize localTpSize
  let st :=
    if (tiledM : Int) = (globalTiledMStart : Int) - 1 ∧ globalTiledMStart % blockSizeM ≠ 0 then
      tpSize - 1
    else
      st0
  (st, segStart, segEnd)

/-- Every active tile `tiledM < cdiv ntokensThisExpert blockSizeM` gets an in-range stage
`stage < tpSize` and ordered in-range segments `segment_start ≤ segment_end < tpSize`. -/
theorem getTileStage_bounds (tiledM rank tpSize localTpSize blockSizeM : Nat)
    (start acc : Nat → Nat)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ tpSize)
    (hrank : rank < tpSize) (hposBM : 0 < blockSizeM)
    (h0 : start 0 = 0) (hacc : ∀ r, acc r = start (r + 1))
    (htiled : tiledM < Routing.cdiv (start tpSize) blockSizeM) :
    let res := getTileStage tiledM rank tpSize localTpSize blockSizeM acc
    res.1 < tpSize ∧ res.2.1 ≤ res.2.2 ∧ res.2.2 < tpSize := by
  have hposTP : 0 < tpSize := Nat.lt_of_le_of_lt (Nat.zero_le _) hrank
  have hacc_last : acc (tpSize - 1) = start tpSize := by
    rw [hacc, Nat.sub_add_cancel hposTP]
  have hmStart_lt : tiledM * blockSizeM < start tpSize := by
    by_contra hge
    push Not at hge
    have hcdiv_le : Routing.cdiv (start tpSize) blockSizeM ≤ tiledM := by
      unfold Routing.cdiv
      rw [Nat.div_le_iff_le_mul_add_pred hposBM, Nat.mul_comm blockSizeM tiledM]
      omega
    omega
  have hmEnd_ge : tiledM * blockSizeM ≤ min (tiledM * blockSizeM + blockSizeM) (start tpSize) - 1 := by
    omega
  have hmEnd_lt : min (tiledM * blockSizeM + blockSizeM) (start tpSize) - 1 < start tpSize := by
    omega
  unfold getTileStage
  rw [hacc_last]
  dsimp only
  have hsegE := bisectRight_prefixSum start acc tpSize
    (min (tiledM * blockSizeM + blockSizeM) (start tpSize) - 1) h0 hacc hmEnd_lt
  have hseg_le : bisectRight acc (tiledM * blockSizeM) tpSize ≤
      bisectRight acc (min (tiledM * blockSizeM + blockSizeM) (start tpSize) - 1) tpSize :=
    bisectRight_mono acc tpSize hmEnd_ge
  refine ⟨?_, hseg_le, hsegE.1⟩
  by_cases hcond : (tiledM : Int) =
      (Routing.cdiv (if rank = 0 then 0 else acc (rank - 1)) blockSizeM : Int) - 1 ∧
      Routing.cdiv (if rank = 0 then 0 else acc (rank - 1)) blockSizeM % blockSizeM ≠ 0
  · rw [if_pos hcond]; exact Nat.sub_lt hposTP Nat.one_pos
  · rw [if_neg hcond]; exact segmentToStage_lt _ rank tpSize localTpSize hposL hdvd hsegE.1 hrank

/-! ## Section 2: Functional model of `threadblock_swizzle_ag_moe_kernel` -/

/-- Outputs written by `threadblock_swizzle_ag_moe_kernel`
(`threadblock_swizzle_ag_moe_triton.py:100-104, 208-214`). -/
structure SwizzleOutputs where
  expertIds : Nat → Int
  tiledM : Nat → Int
  segmentStart : Nat → Int
  segmentEnd : Nat → Int
  ntiles : Nat

/-- Stale pre-kernel contents of the four output arrays. -/
structure SwizzleStale where
  expertIds : Nat → Int
  tiledM : Nat → Int
  segmentStart : Nat → Int
  segmentEnd : Nat → Int

/-- Per-(expert, stage) tile counter table (`ntiles_by_expert_by_stage`, shape `(N_EXPERTS, TP_SIZE)`). -/
abbrev StageHist := Nat → Nat → Nat

/-- Phase A tile count per expert computed from histogram `hist` (`ntiles_by_expert`, L154). -/
def ntilesByExpertFrom (cfg : RoutingConfig) (hist : Hist) (e : Nat) : Nat :=
  Routing.cdiv (ntokensByExpertFrom cfg hist e) cfg.tileSizeM

/-- Phase A inclusive expert tile prefix sum (`ntiles_by_expert_acc`, L155). -/
def ntilesByExpertAccFrom (cfg : RoutingConfig) (hist : Hist) (e : Nat) : Nat :=
  ∑ e' ∈ Finset.range (e + 1), ntilesByExpertFrom cfg hist e'

/-- Phase A total tile count (`ntiles`, L156). -/
def ntilesFrom (cfg : RoutingConfig) (hist : Hist) : Nat :=
  ∑ e ∈ Finset.range cfg.numExperts, ntilesByExpertFrom cfg hist e

theorem ntilesByExpertFrom_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    ntilesByExpertFrom cfg (countBucket cfg topkIds) e = padTilesExpert cfg topkIds e := by
  unfold ntilesByExpertFrom padTilesExpert
  rw [ntokensByExpertFrom_countBucket]

theorem ntilesByExpertAccFrom_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat) (e : Nat) :
    ntilesByExpertAccFrom cfg (countBucket cfg topkIds) e = expertTileStart cfg topkIds (e + 1) := by
  unfold ntilesByExpertAccFrom expertTileStart
  exact Finset.sum_congr rfl fun e' _ => ntilesByExpertFrom_countBucket cfg topkIds e'

theorem ntilesFrom_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat) :
    ntilesFrom cfg (countBucket cfg topkIds) = ntilesPad cfg topkIds := by
  unfold ntilesFrom ntilesPad
  exact Finset.sum_congr rfl fun e _ => ntilesByExpertFrom_countBucket cfg topkIds e

/-- One relaxed GPU `tl.atomic_add(ntiles_by_expert_by_stage_ptr + expert_id * TP_SIZE + stage, 1)`
step (upstream L183), returning the updated counter table and per-lane old counter value
`off_in_expert_in_stage`. -/
def stageHistStep (expertOf stageOf : Nat → Nat)
    (st : StageHist × (Nat → Nat)) (u : Nat) : StageHist × (Nat → Nat) :=
  let e := expertOf u
  let s := stageOf u
  let old := st.1 e s
  (fun e' s' => if e' = e ∧ s' = s then st.1 e' s' + 1 else st.1 e' s',
   fun u' => if u' = u then old else st.2 u')

/-- Phase C (`threadblock_swizzle_ag_moe_triton.py:181-185`): execute the relaxed GPU `atomic_add`
increments over `activeLanes` in schedule order starting from `initCnt` (`fun _ _ => 0` when L181
runs). -/
def runStageHistPhase (expertOf stageOf : Nat → Nat) (initCnt : StageHist)
    (activeLanes : List Nat) : StageHist × (Nat → Nat) :=
  activeLanes.foldl (stageHistStep expertOf stageOf) (initCnt, fun _ => 0)

/-- Phase D inclusive stage prefix sum (`ntiles_by_expert_by_stage_acc`, L190). -/
def ntilesByExpertByStageAccFrom (cnt : StageHist) (e s : Nat) : Nat :=
  ∑ s' ∈ Finset.range (s + 1), cnt e s'

/-- Phase D exclusive stage offset (`off_in_expert_by_stage`, L199–203). -/
def offInExpertByStageFrom (cnt : StageHist) (e s : Nat) : Nat :=
  if s = 0 then 0 else ntilesByExpertByStageAccFrom cnt e (s - 1)

theorem offInExpertByStageFrom_eq_sum (cnt : StageHist) (e s : Nat) :
    offInExpertByStageFrom cnt e s = ∑ s' ∈ Finset.range s, cnt e s' := by
  unfold offInExpertByStageFrom ntilesByExpertByStageAccFrom
  cases s with
  | zero => simp
  | succ k => simp

/-- Phase E masked scatter stores (L208–211) folded over `activeLanes`. -/
def scatterSwizzleOutputs (expertOf segStartOf segEndOf dstOf : Nat → Nat)
    (stale : SwizzleStale) (ntiles : Nat) (activeLanes : List Nat) : SwizzleOutputs :=
  activeLanes.foldl
    (fun out u =>
      let pm := dstOf u
      { expertIds := fun p => if p = pm then (expertOf u : Int) else out.expertIds p
        tiledM := fun p => if p = pm then (u : Int) else out.tiledM p
        segmentStart := fun p => if p = pm then (segStartOf u : Int) else out.segmentStart p
        segmentEnd := fun p => if p = pm then (segEndOf u : Int) else out.segmentEnd p
        ntiles := out.ntiles })
    { expertIds := stale.expertIds
      tiledM := stale.tiledM
      segmentStart := stale.segmentStart
      segmentEnd := stale.segmentEnd
      ntiles := ntiles }

/-- Complete 5-phase model of `threadblock_swizzle_ag_moe_kernel`
(`threadblock_swizzle_ag_moe_triton.py:96-216`), parameterized by:
- `hist` (`ntokens_by_rank_by_expert`, output of Part 1 `calc_sorted_gather_index_kernel`),
- `rank`, `localTpSize`, `ntilesNextPow2`,
- `stale` (initial output buffer contents),
- `initStageCnt` (L181 zero-initialized counter table `fun _ _ => 0`),
- `schedSwiz` (arbitrary atomic execution schedule of active lanes `< ntiles` in Phase C L183). -/
def runThreadblockSwizzleWithInit (cfg : RoutingConfig) (hist : Hist)
    (rank localTpSize ntilesNextPow2 : Nat) (stale : SwizzleStale)
    (initStageCnt : StageHist)
    (schedSwiz : List (Fin (ntilesFrom cfg hist))) : SwizzleOutputs :=
  let nt := ntilesFrom cfg hist
  let accTiles := ntilesByExpertAccFrom cfg hist
  let accRank := ntokensByExpertByRankAccFrom hist
  let bisectOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
  let expertOf := fun u => (bisectOf u).1
  let offByExpertOf := fun u => (bisectOf u).2.1
  let offInExpertOf := fun u => (bisectOf u).2.2
  let stageTri := fun u =>
    getTileStage (offInExpertOf u) rank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expertOf u))
  let stageOf := fun u => (stageTri u).1
  let segStartOf := fun u => (stageTri u).2.1
  let segEndOf := fun u => (stageTri u).2.2
  let activeLanes := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
  let (stageCnt, offInStageOf) := runStageHistPhase expertOf stageOf initStageCnt activeLanes
  let dstOf := fun u =>
    offByExpertOf u + offInExpertByStageFrom stageCnt (expertOf u) (stageOf u) + offInStageOf u
  scatterSwizzleOutputs expertOf segStartOf segEndOf dstOf stale nt activeLanes

/-- Standard `threadblock_swizzle_ag_moe_kernel` execution (with L181 zero-init `fun _ _ => 0`). -/
def runThreadblockSwizzle (cfg : RoutingConfig) (hist : Hist)
    (rank localTpSize ntilesNextPow2 : Nat) (stale : SwizzleStale)
    (schedSwiz : List (Fin (ntilesFrom cfg hist))) : SwizzleOutputs :=
  runThreadblockSwizzleWithInit cfg hist rank localTpSize ntilesNextPow2 stale (fun _ _ => 0) schedSwiz

/-! ## Section 3: Order-independence, bijection, and `SwizzlePerm` discharge -/

/-- Exact count of tiles `u < nt` with `expertOf u = e ∧ stageOf u = s`. -/
def countExpertStage (nt : Nat) (expertOf stageOf : Nat → Nat) (e s : Nat) : Nat :=
  ((Finset.univ : Finset (Fin nt)).filter (fun u => expertOf u.val = e ∧ stageOf u.val = s)).card

private theorem stageHist_prefix_inv (expertOf stageOf : Nat → Nat) :
    ∀ l : List Nat, l.Nodup →
      let res := runStageHistPhase expertOf stageOf (fun _ _ => 0) l
      (∀ e s, res.1 e s =
        (l.filter (fun u => decide (expertOf u = e ∧ stageOf u = s))).length) ∧
      (∀ u ∈ l, res.2 u < res.1 (expertOf u) (stageOf u)) ∧
      (∀ u₁ ∈ l, ∀ u₂ ∈ l,
        expertOf u₁ = expertOf u₂ → stageOf u₁ = stageOf u₂ →
        res.2 u₁ = res.2 u₂ → u₁ = u₂) := by
  intro l
  induction l using List.reverseRecOn with
  | nil =>
    intro _
    exact ⟨fun _ _ => rfl, fun _ h => by simp at h, fun _ h => by simp at h⟩
  | append_singleton l u ih =>
    intro hnd
    have hnd_l : l.Nodup := (List.nodup_append.mp hnd).1
    have hu_nmem : u ∉ l := fun hm =>
      (List.nodup_append.mp hnd).2.2 u hm u (List.mem_singleton.mpr rfl) rfl
    obtain ⟨hcnt, hlt, hinj⟩ := ih hnd_l
    set prev := runStageHistPhase expertOf stageOf (fun _ _ => 0) l with hprev
    have hstep : runStageHistPhase expertOf stageOf (fun _ _ => 0) (l ++ [u]) =
        stageHistStep expertOf stageOf prev u := by
      unfold runStageHistPhase
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      rfl
    rw [hstep]
    have hcnt' : ∀ e s, (stageHistStep expertOf stageOf prev u).1 e s =
        ((l ++ [u]).filter (fun x => decide (expertOf x = e ∧ stageOf x = s))).length := by
      intro e s
      rw [List.filter_append, List.length_append]
      unfold stageHistStep
      dsimp only
      by_cases h : e = expertOf u ∧ s = stageOf u
      · have h' : expertOf u = e ∧ stageOf u = s := ⟨h.1.symm, h.2.symm⟩
        rw [if_pos h]
        simp only [List.filter_cons, List.filter_nil, h', and_self, decide_true, ↓reduceIte,
          List.length_singleton, hcnt e s]
      · have h' : ¬ (expertOf u = e ∧ stageOf u = s) := fun ⟨h1, h2⟩ => h ⟨h1.symm, h2.symm⟩
        rw [if_neg h]
        simp only [List.filter_cons, List.filter_nil, decide_eq_false h', Bool.false_eq_true,
          ↓reduceIte, List.length_nil, Nat.add_zero, hcnt e s]
    have hlt' : ∀ x ∈ l ++ [u],
        (stageHistStep expertOf stageOf prev u).2 x <
          (stageHistStep expertOf stageOf prev u).1 (expertOf x) (stageOf x) := by
      intro x hx
      rcases List.mem_append.mp hx with hxl | hxu
      · have hne : x ≠ u := fun h => hu_nmem (h ▸ hxl)
        unfold stageHistStep
        dsimp only
        rw [if_neg hne]
        have hxlt := hlt x hxl
        split_ifs <;> omega
      · simp only [List.mem_singleton] at hxu
        subst hxu
        unfold stageHistStep
        simp
    have hinj' : ∀ u₁ ∈ l ++ [u], ∀ u₂ ∈ l ++ [u],
        expertOf u₁ = expertOf u₂ → stageOf u₁ = stageOf u₂ →
        (stageHistStep expertOf stageOf prev u).2 u₁ =
          (stageHistStep expertOf stageOf prev u).2 u₂ → u₁ = u₂ := by
      intro u₁ hu₁ u₂ hu₂ he hs hval
      rcases List.mem_append.mp hu₁ with h1l | h1u <;>
      rcases List.mem_append.mp hu₂ with h2l | h2u
      · have hne1 : u₁ ≠ u := fun h => hu_nmem (h ▸ h1l)
        have hne2 : u₂ ≠ u := fun h => hu_nmem (h ▸ h2l)
        unfold stageHistStep at hval; dsimp only at hval
        rw [if_neg hne1, if_neg hne2] at hval
        exact hinj u₁ h1l u₂ h2l he hs hval
      · simp only [List.mem_singleton] at h2u; subst h2u
        have hne1 : u₁ ≠ u₂ := fun h => hu_nmem (h ▸ h1l)
        unfold stageHistStep at hval; dsimp only at hval
        rw [if_neg hne1, if_pos rfl] at hval
        have hlt1 := hlt u₁ h1l
        rw [he, hs] at hlt1
        omega
      · simp only [List.mem_singleton] at h1u; subst h1u
        have hne2 : u₂ ≠ u₁ := fun h => hu_nmem (h ▸ h2l)
        unfold stageHistStep at hval; dsimp only at hval
        rw [if_pos rfl, if_neg hne2] at hval
        have hlt2 := hlt u₂ h2l
        rw [← he, ← hs] at hlt2
        omega
      · simp only [List.mem_singleton] at h1u h2u
        exact h1u.trans h2u.symm
    exact ⟨hcnt', hlt', hinj'⟩

private theorem scatterSwizzleOutputs_apply (expertOf segStartOf segEndOf dstOf : Nat → Nat)
    (stale : SwizzleStale) (nt : Nat) :
    ∀ l : List Nat,
      (∀ u₁ ∈ l, ∀ u₂ ∈ l, dstOf u₁ = dstOf u₂ → u₁ = u₂) →
      let out := scatterSwizzleOutputs expertOf segStartOf segEndOf dstOf stale nt l
      out.ntiles = nt ∧
      ∀ u ∈ l,
        out.expertIds (dstOf u) = (expertOf u : Int) ∧
        out.tiledM (dstOf u) = (u : Int) ∧
        out.segmentStart (dstOf u) = (segStartOf u : Int) ∧
        out.segmentEnd (dstOf u) = (segEndOf u : Int) := by
  intro l
  induction l using List.reverseRecOn with
  | nil =>
    intro _
    exact ⟨rfl, fun _ h => by simp at h⟩
  | append_singleton l a ih =>
    intro hinj
    have hinj_l : ∀ u₁ ∈ l, ∀ u₂ ∈ l, dstOf u₁ = dstOf u₂ → u₁ = u₂ :=
      fun u₁ h1 u₂ h2 heq => hinj u₁ (List.mem_append_left _ h1) u₂ (List.mem_append_left _ h2) heq
    obtain ⟨hnt, hprev⟩ := ih hinj_l
    have hstep : scatterSwizzleOutputs expertOf segStartOf segEndOf dstOf stale nt (l ++ [a]) =
        let out := scatterSwizzleOutputs expertOf segStartOf segEndOf dstOf stale nt l
        let pm := dstOf a
        { expertIds := fun p => if p = pm then (expertOf a : Int) else out.expertIds p
          tiledM := fun p => if p = pm then (a : Int) else out.tiledM p
          segmentStart := fun p => if p = pm then (segStartOf a : Int) else out.segmentStart p
          segmentEnd := fun p => if p = pm then (segEndOf a : Int) else out.segmentEnd p
          ntiles := out.ntiles } := by
      unfold scatterSwizzleOutputs
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
    rw [hstep]
    refine ⟨hnt, fun u hu => ?_⟩
    rcases List.mem_append.mp hu with hul | hua
    · by_cases heq : dstOf u = dstOf a
      · have hua' : u = a :=
          hinj u (List.mem_append_left _ hul) a (List.mem_append_right _ (List.mem_singleton.mpr rfl)) heq
        subst hua'
        simp
      · simp only [if_neg heq]
        exact hprev u hul
    · simp only [List.mem_singleton] at hua
      subst hua
      simp

/-- **Headline Part 2 theorem (`threadblock_swizzle_ag_moe_kernel` discharges `SwizzlePerm` and
`ntiles_pad`)**: for ANY `ValidTopkIds`, ANY `rank < tpSize`, ANY `0 < localTpSize ∣ tpSize`,
ANY `ntilesNextPow2 ≥ ntilesPad cfg topkIds`, ANY stale output buffers, and ANY atomic schedule
`schedSwiz` of the relaxed GPU `tl.atomic_add` at L183:
1. `out.ntiles = ntilesPad cfg topkIds` and `out.ntiles ≤ cfg.numBlockM` (discharging `hntp`!),
2. `SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds) out.tiledM out.expertIds`
   (zero `SwizzlePerm` premise!),
3. every running tile `pm < out.ntiles` has ordered in-range segments
   `0 ≤ out.segmentStart pm ≤ out.segmentEnd pm < cfg.tpSize`, and
4. the swizzle permutes **within** each expert's tile interval:
   `out.expertIds pm = preExpertOfTile cfg topkIds pm`. -/
theorem threadblockSwizzle_discharges_swizzlePerm
    (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (rank localTpSize ntilesNextPow2 : Nat) (stale : SwizzleStale)
    (schedSwiz : List (Fin (ntilesFrom cfg (countBucket cfg topkIds))))
    (hvalid : ValidTopkIds cfg topkIds)
    (hrank : rank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg topkIds ≤ ntilesNextPow2)
    (hSched : IsAtomicSchedule (ntilesFrom cfg (countBucket cfg topkIds)) schedSwiz) :
    let out := runThreadblockSwizzle cfg (countBucket cfg topkIds) rank localTpSize
      ntilesNextPow2 stale schedSwiz
    out.ntiles = ntilesPad cfg topkIds ∧
    out.ntiles ≤ cfg.numBlockM ∧
    SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds) out.tiledM out.expertIds ∧
    (∀ pm < out.ntiles,
      0 ≤ out.segmentStart pm ∧ out.segmentStart pm ≤ out.segmentEnd pm ∧
      out.segmentEnd pm < (cfg.tpSize : Int)) ∧
    (∀ pm < out.ntiles, out.expertIds pm = (preExpertOfTile cfg topkIds pm : Int)) := by
  set nt := ntilesPad cfg topkIds with hnt_def
  have hnt_eq : ntilesFrom cfg (countBucket cfg topkIds) = nt := ntilesFrom_countBucket cfg topkIds
  -- Unfold `runThreadblockSwizzle` and name its intermediate maps.
  unfold runThreadblockSwizzle runThreadblockSwizzleWithInit
  dsimp only
  set accTiles := ntilesByExpertAccFrom cfg (countBucket cfg topkIds)
  set accRank := ntokensByExpertByRankAccFrom (countBucket cfg topkIds)
  set bisectOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
  set expertOf := fun u => (bisectOf u).1
  set offByExpertOf := fun u => (bisectOf u).2.1
  set offInExpertOf := fun u => (bisectOf u).2.2
  set stageTri := fun u =>
    getTileStage (offInExpertOf u) rank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expertOf u))
  set stageOf := fun u => (stageTri u).1
  set segStartOf := fun u => (stageTri u).2.1
  set segEndOf := fun u => (stageTri u).2.2
  set activeLanes := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
  set histRes := runStageHistPhase expertOf stageOf (fun _ _ => 0) activeLanes
  set stageCnt := histRes.1
  set offInStageOf := histRes.2
  set dstOf := fun u =>
    offByExpertOf u + offInExpertByStageFrom stageCnt (expertOf u) (stageOf u) + offInStageOf u
  -- Because `nt ≤ ntilesNextPow2`, `activeLanes` is a nodup enumeration of `{0, ..., nt - 1}`.
  have hactive_eq : activeLanes = schedSwiz.map Fin.val := by
    apply List.filter_eq_self.mpr
    intro u hu
    obtain ⟨f, _, rfl⟩ := List.mem_map.mp hu
    exact decide_eq_true (lt_of_lt_of_le (hnt_eq ▸ f.isLt) hpow2)
  have hactive_nodup : activeLanes.Nodup := by
    rw [hactive_eq]
    exact hSched.1.map Fin.val_injective
  have hactive_mem : ∀ u, u ∈ activeLanes ↔ u < nt := by
    intro u
    rw [hactive_eq]
    constructor
    · intro hu
      obtain ⟨f, _, rfl⟩ := List.mem_map.mp hu
      exact hnt_eq ▸ f.isLt
    · intro hu
      exact List.mem_map.mpr ⟨⟨u, hnt_eq.symm ▸ hu⟩, hSched.2 _, rfl⟩
  -- Bisect properties for every `u < nt`.
  have hbisect : ∀ u < nt,
      expertOf u = preExpertOfTile cfg topkIds u ∧
      expertOf u < cfg.numExperts ∧
      offByExpertOf u = expertTileStart cfg topkIds (expertOf u) ∧
      expertTileStart cfg topkIds (expertOf u) ≤ u ∧
      u < expertTileStart cfg topkIds (expertOf u + 1) ∧
      offInExpertOf u < padTilesExpert cfg topkIds (expertOf u) := by
    intro u hu
    have h0 : expertTileStart cfg topkIds 0 = 0 := by simp [expertTileStart]
    have hacc : ∀ i, accTiles i = expertTileStart cfg topkIds (i + 1) :=
      ntilesByExpertAccFrom_countBucket cfg topkIds
    have hstartN : expertTileStart cfg topkIds cfg.numExperts = nt := rfl
    have hb := bisectRightWithOffset_prefixSum (expertTileStart cfg topkIds) accTiles
      cfg.numExperts u h0 hacc (hstartN.symm ▸ hu)
    have hpe : preExpertOfTile cfg topkIds u = expertOf u :=
      preExpertOfTile_eq_of_mem cfg topkIds hb.1 hb.2.2.1 hb.2.2.2.1
    have hsucc := expertTileStart_succ cfg topkIds (expertOf u)
    refine ⟨hpe.symm, hb.1, hb.2.1, hb.2.2.1, hb.2.2.2.1, ?_⟩
    have hlo : expertTileStart cfg topkIds (expertOf u) ≤ u := hb.2.2.1
    have hhi : u < expertTileStart cfg topkIds (expertOf u + 1) := hb.2.2.2.1
    have hrem : offInExpertOf u = u - expertTileStart cfg topkIds (expertOf u) := hb.2.2.2.2
    rw [hsucc] at hhi
    omega
  -- Stage and segment bounds for every `u < nt`.
  have hstage : ∀ u < nt,
      stageOf u < cfg.tpSize ∧ segStartOf u ≤ segEndOf u ∧ segEndOf u < cfg.tpSize := by
    intro u hu
    obtain ⟨_, _, _, _, _, hoff_lt⟩ := hbisect u hu
    have h0 : rankStart cfg topkIds (expertOf u) 0 = 0 := by simp [rankStart]
    have hacc : ∀ r, accRank (expertOf u) r = rankStart cfg topkIds (expertOf u) (r + 1) := by
      intro r
      change ntokensByExpertByRankAccFrom (countBucket cfg topkIds) (expertOf u) r = _
      rw [ntokensByExpertByRankAccFrom_countBucket]
      rfl
    have htiled : offInExpertOf u < Routing.cdiv (rankStart cfg topkIds (expertOf u) cfg.tpSize) cfg.tileSizeM := by
      rw [rankStart_tpSize]
      exact hoff_lt
    exact getTileStage_bounds (offInExpertOf u) rank cfg.tpSize localTpSize cfg.tileSizeM
      (rankStart cfg topkIds (expertOf u)) (accRank (expertOf u))
      hposL hdvd hrank cfg.posTile h0 hacc htiled
  -- Phase C stage-histogram invariants.
  obtain ⟨hcnt, hoff_lt, hoff_inj⟩ := stageHist_prefix_inv expertOf stageOf activeLanes hactive_nodup
  -- Count identity: `stageCnt e s = countExpertStage nt expertOf stageOf e s`.
  have hcnt_eq : ∀ e s, stageCnt e s = countExpertStage nt expertOf stageOf e s := by
    intro e s
    change histRes.1 e s = _
    rw [hcnt e s]
    unfold countExpertStage
    rw [← List.toFinset_card_of_nodup (hactive_nodup.filter _)]
    have hcard : (activeLanes.filter (fun u => decide (expertOf u = e ∧ stageOf u = s))).toFinset.card =
        ((Finset.univ : Finset (Fin nt)).filter (fun u => expertOf u.val = e ∧ stageOf u.val = s)).card := by
      apply Finset.card_bij (fun u hu => ⟨u, (hactive_mem u).mp (List.mem_filter.mp (List.mem_toFinset.mp hu)).1⟩)
      · intro u hu
        have h1 := List.mem_filter.mp (List.mem_toFinset.mp hu)
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, of_decide_eq_true h1.2⟩
      · intro u₁ _ u₂ _ h
        exact congrArg Fin.val h
      · intro f hf
        have h1 := (Finset.mem_filter.mp hf).2
        refine ⟨f.val, ?_, rfl⟩
        exact List.mem_toFinset.mpr (List.mem_filter.mpr ⟨(hactive_mem f.val).mpr f.isLt, decide_eq_true h1⟩)
    exact hcard
  -- Sum of stage counts for expert `e < numExperts` equals `padTilesExpert cfg topkIds e`!
  have hsum_stage : ∀ e < cfg.numExperts,
      ∑ s ∈ Finset.range cfg.tpSize, stageCnt e s = padTilesExpert cfg topkIds e := by
    intro e he
    simp_rw [hcnt_eq]
    unfold countExpertStage
    rw [← Finset.card_biUnion]
    · have hunion : (Finset.range cfg.tpSize).biUnion
          (fun s => (Finset.univ : Finset (Fin nt)).filter (fun u => expertOf u.val = e ∧ stageOf u.val = s)) =
          (Finset.univ : Finset (Fin nt)).filter (fun u => expertOf u.val = e) := by
        ext u
        simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_filter, Finset.mem_univ, true_and]
        constructor
        · rintro ⟨_, _, heu, _⟩; exact heu
        · intro heu; exact ⟨stageOf u.val, (hstage u.val u.isLt).1, heu, rfl⟩
      rw [hunion]
      -- Tiles with `expertOf u = e` are precisely `[expertTileStart e, expertTileStart (e + 1))`.
      have hcard_eq : ((Finset.univ : Finset (Fin nt)).filter (fun u => expertOf u.val = e)).card =
          (Finset.range (padTilesExpert cfg topkIds e)).card := by
        apply Finset.card_bij (fun u _ => u.val - expertTileStart cfg topkIds e)
        · intro u hu
          have heu : expertOf u.val = e := (Finset.mem_filter.mp hu).2
          obtain ⟨_, _, _, hlo, hhi, _⟩ := hbisect u.val u.isLt
          rw [heu] at hlo hhi
          rw [expertTileStart_succ] at hhi
          exact Finset.mem_range.mpr (by omega)
        · intro u₁ hu₁ u₂ hu₂ hsub
          have he1 : expertOf u₁.val = e := (Finset.mem_filter.mp hu₁).2
          have he2 : expertOf u₂.val = e := (Finset.mem_filter.mp hu₂).2
          have hlo1 := (hbisect u₁.val u₁.isLt).2.2.2.1
          have hlo2 := (hbisect u₂.val u₂.isLt).2.2.2.1
          rw [he1] at hlo1; rw [he2] at hlo2
          exact Fin.ext (by omega)
        · intro k hk
          have hk_lt : k < padTilesExpert cfg topkIds e := Finset.mem_range.mp hk
          set u := expertTileStart cfg topkIds e + k
          have hu_hi : u < expertTileStart cfg topkIds (e + 1) := by
            rw [expertTileStart_succ]; omega
          have hu_lt : u < nt :=
            lt_of_lt_of_le hu_hi (expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt he))
          have hpe : preExpertOfTile cfg topkIds u = e :=
            preExpertOfTile_eq_of_mem cfg topkIds he (by omega) hu_hi
          have heu : expertOf u = e := (hbisect u hu_lt).1.trans hpe
          refine ⟨⟨u, hu_lt⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, heu⟩, ?_⟩
          show expertTileStart cfg topkIds e + k - expertTileStart cfg topkIds e = k
          omega
      rw [hcard_eq, Finset.card_range]
    · intro s₁ _ s₂ _ hne
      show Disjoint _ _
      rw [Finset.disjoint_left]
      intro u hu₁ hu₂
      simp only [Finset.mem_filter] at hu₁ hu₂
      exact hne (hu₁.2.2.symm.trans hu₂.2.2)
  -- Helper: within expert `e`, `offInExpertByStageFrom stageCnt e s + k < padTilesExpert e`.
  have hwithin_expert : ∀ u < nt,
      offInExpertByStageFrom stageCnt (expertOf u) (stageOf u) + offInStageOf u <
        padTilesExpert cfg topkIds (expertOf u) := by
    intro u hu
    have he := (hbisect u hu).2.1
    have hs := (hstage u hu).1
    have hk : offInStageOf u < stageCnt (expertOf u) (stageOf u) :=
      hoff_lt u ((hactive_mem u).mpr hu)
    rw [offInExpertByStageFrom_eq_sum]
    have hsum_le : (∑ s' ∈ Finset.range (stageOf u + 1), stageCnt (expertOf u) s') ≤
        ∑ s' ∈ Finset.range cfg.tpSize, stageCnt (expertOf u) s' :=
      Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_of_lt hs))
    rw [Finset.sum_range_succ, hsum_stage (expertOf u) he] at hsum_le
    omega
  -- Destination bounds: `dstOf u` lies inside `[expertTileStart (expertOf u), expertTileStart (expertOf u + 1)) ⊆ [0, nt)`.
  have hdst_interval : ∀ u < nt,
      expertTileStart cfg topkIds (expertOf u) ≤ dstOf u ∧
      dstOf u < expertTileStart cfg topkIds (expertOf u + 1) := by
    intro u hu
    have hoff_eq := (hbisect u hu).2.2.1
    have hwi := hwithin_expert u hu
    have hsucc := expertTileStart_succ cfg topkIds (expertOf u)
    change expertTileStart cfg topkIds (expertOf u) ≤
        offByExpertOf u + offInExpertByStageFrom stageCnt (expertOf u) (stageOf u) + offInStageOf u ∧
      offByExpertOf u + offInExpertByStageFrom stageCnt (expertOf u) (stageOf u) + offInStageOf u <
        expertTileStart cfg topkIds (expertOf u + 1)
    rw [hoff_eq, hsucc]
    omega
  have hdst_lt : ∀ u < nt, dstOf u < nt := by
    intro u hu
    have he := (hbisect u hu).2.1
    exact lt_of_lt_of_le (hdst_interval u hu).2 (expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt he))
  -- Destination injectivity on `{0, ..., nt - 1}`!
  have hdst_inj : ∀ u₁ < nt, ∀ u₂ < nt, dstOf u₁ = dstOf u₂ → u₁ = u₂ := by
    intro u₁ hu₁ u₂ hu₂ hdeq
    have hi1 := hdst_interval u₁ hu₁
    have hi2 := hdst_interval u₂ hu₂
    have hi1_lo : expertTileStart cfg topkIds (expertOf u₁) ≤ dstOf u₂ := hdeq ▸ hi1.1
    have hi1_hi : dstOf u₂ < expertTileStart cfg topkIds (expertOf u₁ + 1) := hdeq ▸ hi1.2
    have hi2_lo : expertTileStart cfg topkIds (expertOf u₂) ≤ dstOf u₂ := hi2.1
    have hi2_hi : dstOf u₂ < expertTileStart cfg topkIds (expertOf u₂ + 1) := hi2.2
    -- First show `expertOf u₁ = expertOf u₂`.
    have heq_e : expertOf u₁ = expertOf u₂ := by
      by_contra hne
      rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
      · have hmono : expertTileStart cfg topkIds (expertOf u₁ + 1) ≤ expertTileStart cfg topkIds (expertOf u₂) :=
          expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt hlt)
        omega
      · have hmono : expertTileStart cfg topkIds (expertOf u₂ + 1) ≤ expertTileStart cfg topkIds (expertOf u₁) :=
          expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt hgt)
        omega
    -- Next show `stageOf u₁ = stageOf u₂`.
    have hoff1 := (hbisect u₁ hu₁).2.2.1
    have hoff2 := (hbisect u₂ hu₂).2.2.1
    have hk1 : offInStageOf u₁ < stageCnt (expertOf u₁) (stageOf u₁) :=
      hoff_lt u₁ ((hactive_mem u₁).mpr hu₁)
    have hk2 : offInStageOf u₂ < stageCnt (expertOf u₁) (stageOf u₂) :=
      heq_e ▸ hoff_lt u₂ ((hactive_mem u₂).mpr hu₂)
    have hdeq' : offInExpertByStageFrom stageCnt (expertOf u₁) (stageOf u₁) + offInStageOf u₁ =
        offInExpertByStageFrom stageCnt (expertOf u₁) (stageOf u₂) + offInStageOf u₂ := by
      have htmp : offByExpertOf u₁ + offInExpertByStageFrom stageCnt (expertOf u₁) (stageOf u₁) + offInStageOf u₁ =
          offByExpertOf u₂ + offInExpertByStageFrom stageCnt (expertOf u₂) (stageOf u₂) + offInStageOf u₂ := hdeq
      rw [hoff1, hoff2, ← heq_e] at htmp
      omega
    have heq_s : stageOf u₁ = stageOf u₂ := by
      by_contra hne
      rw [offInExpertByStageFrom_eq_sum, offInExpertByStageFrom_eq_sum] at hdeq'
      rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
      · have hmono : (∑ s' ∈ Finset.range (stageOf u₁ + 1), stageCnt (expertOf u₁) s') ≤
            ∑ s' ∈ Finset.range (stageOf u₂), stageCnt (expertOf u₁) s' :=
          Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_of_lt hlt))
        rw [Finset.sum_range_succ] at hmono
        omega
      · have hmono : (∑ s' ∈ Finset.range (stageOf u₂ + 1), stageCnt (expertOf u₁) s') ≤
            ∑ s' ∈ Finset.range (stageOf u₁), stageCnt (expertOf u₁) s' :=
          Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_of_lt hgt))
        rw [Finset.sum_range_succ] at hmono
        omega
    -- Finally show `offInStageOf u₁ = offInStageOf u₂`, hence `u₁ = u₂` by `hoff_inj`!
    have heq_k : offInStageOf u₁ = offInStageOf u₂ := by
      rw [heq_s] at hdeq'
      omega
    exact hoff_inj u₁ ((hactive_mem u₁).mpr hu₁) u₂ ((hactive_mem u₂).mpr hu₂) heq_e heq_s heq_k
  -- Build the bijection `fwd : Fin nt ≃ Fin nt` (`u ↦ dstOf u`) and its inverse `perm = fwd.symm`.
  let fwdFn : Fin nt → Fin nt := fun u => ⟨dstOf u.val, hdst_lt u.val u.isLt⟩
  have hfwd_inj : Function.Injective fwdFn := fun u₁ u₂ h =>
    Fin.ext (hdst_inj u₁.val u₁.isLt u₂.val u₂.isLt (congrArg Fin.val h))
  let fwd : Equiv.Perm (Fin nt) := Equiv.ofBijective fwdFn (Finite.injective_iff_bijective.mp hfwd_inj)
  let perm : Equiv.Perm (Fin nt) := fwd.symm
  -- Apply `scatterSwizzleOutputs_apply`.
  have hsc_inj : ∀ u₁ ∈ activeLanes, ∀ u₂ ∈ activeLanes, dstOf u₁ = dstOf u₂ → u₁ = u₂ :=
    fun u₁ h1 u₂ h2 heq => hdst_inj u₁ ((hactive_mem u₁).mp h1) u₂ ((hactive_mem u₂).mp h2) heq
  obtain ⟨hnt_out, hsc⟩ :=
    scatterSwizzleOutputs_apply expertOf segStartOf segEndOf dstOf stale
      (ntilesFrom cfg (countBucket cfg topkIds)) activeLanes hsc_inj
  have hnt_out' : (scatterSwizzleOutputs expertOf segStartOf segEndOf dstOf stale
      (ntilesFrom cfg (countBucket cfg topkIds)) activeLanes).ntiles = nt := hnt_out.trans hnt_eq
  -- For every `pm < nt`, `u := perm ⟨pm, hpm⟩` satisfies `dstOf u.val = pm`!
  have hdst_perm : ∀ (pm : Nat) (hpm : pm < nt), dstOf (perm ⟨pm, hpm⟩).val = pm := by
    intro pm hpm
    have h := fwd.apply_symm_apply ⟨pm, hpm⟩
    exact congrArg Fin.val h
  refine ⟨hnt_out', hnt_out'.symm ▸ ntilesPad_le_numBlockM cfg topkIds hvalid, ?_, ?_, ?_⟩
  · -- `SwizzlePerm`
    refine ⟨perm, ?_, ?_⟩
    · intro pm hpm
      set u := perm ⟨pm, hpm⟩
      have hval := hsc u.val ((hactive_mem u.val).mpr u.isLt)
      rw [hdst_perm pm hpm] at hval
      exact hval.2.1
    · intro pm hpm
      set u := perm ⟨pm, hpm⟩
      have hval := hsc u.val ((hactive_mem u.val).mpr u.isLt)
      rw [hdst_perm pm hpm] at hval
      rw [hval.1, (hbisect u.val u.isLt).1]
  · -- Ordered in-range segments
    intro pm hpm
    rw [hnt_out'] at hpm
    set u := perm ⟨pm, hpm⟩
    have hval := hsc u.val ((hactive_mem u.val).mpr u.isLt)
    rw [hdst_perm pm hpm] at hval
    have hst := hstage u.val u.isLt
    rw [hval.2.2.1, hval.2.2.2]
    exact ⟨Int.natCast_nonneg _, Int.ofNat_le.mpr hst.2.1, Int.ofNat_lt.mpr hst.2.2⟩
  · -- In-expert permutation preservation: `expertIds pm = preExpertOfTile pm`
    intro pm hpm
    rw [hnt_out'] at hpm
    set u := perm ⟨pm, hpm⟩
    have hval := hsc u.val ((hactive_mem u.val).mpr u.isLt)
    rw [hdst_perm pm hpm] at hval
    have hi := hdst_interval u.val u.isLt
    rw [hdst_perm pm hpm] at hi
    have he := (hbisect u.val u.isLt).2.1
    have hpe : preExpertOfTile cfg topkIds pm = expertOf u.val :=
      preExpertOfTile_eq_of_mem cfg topkIds he hi.1 hi.2
    rw [hval.1, hpe]

#axiomsClean bisectRight_prefixSum
#axiomsClean segmentToStageInt_bounds
#axiomsClean getTileStage_bounds
#axiomsClean threadblockSwizzle_discharges_swizzlePerm

/--
info: Trust assumptions used by bisectRight_prefixSum:
  none
-/
#guard_msgs in
#print_trust_assumptions bisectRight_prefixSum

/--
info: Trust assumptions used by segmentToStageInt_bounds:
  none
-/
#guard_msgs in
#print_trust_assumptions segmentToStageInt_bounds

/--
info: Trust assumptions used by getTileStage_bounds:
  none
-/
#guard_msgs in
#print_trust_assumptions getTileStage_bounds

/--
info: Trust assumptions used by threadblockSwizzle_discharges_swizzlePerm:
  none
-/
#guard_msgs in
#print_trust_assumptions threadblockSwizzle_discharges_swizzlePerm

/-! ## Section 4: Quoted-source structural correspondence (`SwizzleSources.lean`) -/

/-- `setupLoadTwoByTwo` (`SwizzleSources.lean`, upstream L138–149) lowers by `rfl` to a 9-statement
`ComputeKernel` reading `ntokens_by_rank_by_expert_ptr`. -/
theorem setupLoadTwoByTwo_structure
    (p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 : RegionName) (rank : Int) :
    ∃ ins outs body,
      setupLoadTwoByTwo p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 rank = .mk ins outs body ∧
      ins = [p0] ∧ body.length = 9 :=
  ⟨_, _, _, rfl, rfl, rfl⟩

/-- `tileIndexPhase` (`SwizzleSources.lean`, upstream L163–166) lowers by `rfl` to a `.code` node
followed by a `__syncthreads()` CTA barrier site. -/
theorem tileIndexPhase_structure (NT2 : Nat) (ntiles : Int) :
    ∃ stmts barSite,
      (tileIndexPhase NT2 ntiles).nodes = [.code stmts, .site barSite] ∧
      barSite.call = .extra .barrier :=
  ⟨_, _, rfl, rfl⟩

/-- `stageHistZeroTwoByTwo` (`SwizzleSources.lean`, upstream L138–145, L181–182) lowers by `rfl`
to a `.code` node (zeroing `ntiles_by_expert_by_stage`) followed by a `__syncthreads()` barrier. -/
theorem stageHistZeroTwoByTwo_structure
    (p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 : RegionName) (rank : Int) :
    ∃ stmts barSite,
      (stageHistZeroTwoByTwo p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 rank).nodes =
        [.code stmts, .site barSite] ∧
      barSite.call = .extra .barrier :=
  ⟨_, _, rfl, rfl⟩

/-- `stageHistAtomicPhase` (`SwizzleSources.lean`, upstream L163–164, L182–185) lowers by `rfl` to
prelude code, a `__syncthreads()` CTA barrier, address-computation code, a relaxed GPU
`tl.atomic_add` site with a result register (which the following code node binds to
`off_in_expert_in_stage`), and a trailing `__syncthreads()` CTA barrier. -/
theorem stageHistAtomicPhase_structure
    (stageHistR expInR stageInR : RegionName) (TP NT2 : Nat) (ntiles : Int) :
    ∃ pre bar1 addrCode atomicSite bindCode bar2,
      (stageHistAtomicPhase stageHistR expInR stageInR TP NT2 ntiles).nodes =
        [.code pre, .site bar1, .code addrCode, .site atomicSite, .code bindCode, .site bar2] ∧
      bar1.call = .extra .barrier ∧
      (∃ ptr mask inc, atomicSite.call =
        .extra (.memory ptr mask (.atomic .gpu .relaxed) (.add inc))) ∧
      atomicSite.dest.isSome = Bool.true ∧
      bar2.call = .extra .barrier :=
  ⟨_, _, _, _, _, _, rfl, rfl, ⟨_, _, _, rfl⟩, rfl, rfl⟩

/-- `swizzleScatterPhase` (`SwizzleSources.lean`, upstream L163–164, L199–211) lowers by `rfl` to
prelude code (prefix-sum offset lookup + destination index computation), a `__syncthreads()` CTA
barrier, and a 4-statement post-barrier `.code` block (the four masked output stores into
`expert_id_ptr`, `tiled_m_ptr`, `segment_start_ptr`, and `segment_end_ptr`). -/
theorem swizzleScatterPhase_structure
    (accR expR tiledR segSR segER expInR stageInR offExpInR offStageInR segSInR segEInR : RegionName)
    (TP NT2 : Nat) (ntiles : Int) :
    ∃ pre barSite post,
      (swizzleScatterPhase accR expR tiledR segSR segER expInR stageInR offExpInR offStageInR
        segSInR segEInR TP NT2 ntiles).nodes =
        [.code pre, .site barSite, .code post] ∧
      barSite.call = .extra .barrier ∧
      post.length = 4 :=
  ⟨_, _, _, rfl, rfl, rfl⟩

#axiomsClean setupLoadTwoByTwo_structure
#axiomsClean tileIndexPhase_structure
#axiomsClean stageHistZeroTwoByTwo_structure
#axiomsClean stageHistAtomicPhase_structure
#axiomsClean swizzleScatterPhase_structure

/--
info: Trust assumptions used by setupLoadTwoByTwo_structure:
  none
-/
#guard_msgs in
#print_trust_assumptions setupLoadTwoByTwo_structure

/--
info: Trust assumptions used by tileIndexPhase_structure:
  none
-/
#guard_msgs in
#print_trust_assumptions tileIndexPhase_structure

/--
info: Trust assumptions used by stageHistZeroTwoByTwo_structure:
  none
-/
#guard_msgs in
#print_trust_assumptions stageHistZeroTwoByTwo_structure

/--
info: Trust assumptions used by stageHistAtomicPhase_structure:
  none
-/
#guard_msgs in
#print_trust_assumptions stageHistAtomicPhase_structure

/--
info: Trust assumptions used by swizzleScatterPhase_structure:
  none
-/
#guard_msgs in
#print_trust_assumptions swizzleScatterPhase_structure

/-! ## Section 5: End-to-end Part 1 + Part 2 composition (ZERO `SwizzlePerm` premise!) -/

/-- Composed two-kernel routing pipeline (`calc_sorted_gather_index_kernel` →
`threadblock_swizzle_ag_moe_kernel`, `allgather_group_gemm_fixed.py:186, 238`):
Part 1's histogram output `out1.1` (`ntokens_by_rank_by_expert`) feeds directly into Part 2. -/
def runRoutingAndSwizzle (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (rank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1))) :
    (Nat → Int) × SwizzleOutputs :=
  let out1 := runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter
  let out2 := runThreadblockSwizzle cfg out1.1 rank localTpSize ntilesNextPow2 staleSwiz schedSwiz
  (out1.2.2, out2)

/-- **End-to-end Part 1 + Part 2 discharge of `RoutingTables` (ZERO `SwizzlePerm` premise!)**:
for ANY valid `topkIds`, ANY atomic schedules `(schedHist, schedScatter)` of
`calc_sorted_gather_index_kernel`, and ANY atomic schedule `schedSwiz` of
`threadblock_swizzle_ag_moe_kernel` (on any rank `rank < tpSize`, any `0 < localTpSize ∣ tpSize`,
and any `ntilesNextPow2 ≥ ntilesPad`), the composed routing + swizzle pipeline discharges D6's
`RoutingTables` with `ntilesPad := out2.ntiles`! Zero extra trust assumptions. -/
theorem routing_swizzle_discharges_routingTables
    (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (rank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1)))
    (hvalid : ValidTopkIds cfg topkIds)
    (hrank : rank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg topkIds ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1) schedSwiz) :
    let res := runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter schedSwiz
    res.2.ntiles = ntilesPad cfg topkIds ∧
    RoutingTables cfg.M cfg.tileSizeM res.2.ntiles cfg.numBlockM
      res.2.tiledM res.1 res.2.expertIds topkIds := by
  obtain ⟨hcnt, -, hsorted⟩ :=
    calcSortedGatherIndex_order_independent cfg topkIds staleSorted schedHist schedScatter
      hvalid hHist hScatter
  have hhist_eq : (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1 =
      countBucket cfg topkIds := funext fun r => funext fun e => hcnt r e
  unfold runRoutingAndSwizzle
  dsimp only
  generalize h1 : (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1 = hist at *
  subst hhist_eq
  obtain ⟨hnt, -, hswizPerm, -, -⟩ :=
    threadblockSwizzle_discharges_swizzlePerm cfg topkIds rank localTpSize ntilesNextPow2 staleSwiz
      schedSwiz hvalid hrank hposL hdvd hpow2 hSwiz
  refine ⟨hnt, ?_⟩
  rw [hnt]
  exact sortedGatherTables_swizzle_discharges_routingTables cfg topkIds (ntilesPad cfg topkIds)
    (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).2.2
    _ _ (preExpertOfTile cfg topkIds) hsorted hswizPerm

/-- **Whole-launch composition into signed `Consumer.consumer_launch` (ZERO `SwizzlePerm` premise)**:
sits **beside** signed `Consumer.consumer_launch` and `RoutingKernels.routing_to_consumer_launch`.
Discharges BOTH `RoutingTables` AND `ntiles_pad` directly from Part 1 + Part 2 (`runRoutingAndSwizzle`),
yielding the full 6-part distributed judgment on signed `consumerLaunch` with ONLY A20
`d6_fixed_allgather_gathered`. -/
theorem routing_swizzle_to_consumer_launch (σ₀ : DistState) (rank : Rank)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (a b c sorted experts tiled ntiles : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat) (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hvalid : ValidTopkIds cfg topkIds)
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg topkIds ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1) schedSwiz)
    (hsorted_mem : tbl (σ₀.view (gridAgent rank 0)) sorted =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter schedSwiz).1)
    (htiled_mem : tbl (σ₀.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter schedSwiz).2.tiledM)
    (hexperts_mem : tbl (σ₀.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter schedSwiz).2.expertIds)
    (hntp_mem : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 =
      ((runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter schedSwiz).2.ntiles : Int))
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
  obtain ⟨hnt, hroute⟩ :=
    routing_swizzle_discharges_routingTables cfg topkIds staleSorted staleSwiz swizRank localTpSize
      ntilesNextPow2 schedHist schedScatter schedSwiz hvalid hswizRank hposL hdvd hpow2 hHist
      hScatter hSwiz
  rw [← hsorted_mem, ← htiled_mem, ← hexperts_mem] at hroute
  exact consumer_launch σ₀ rank (cfg.toShape K bk posBk) a b c sorted experts tiled ntiles
    cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn cfg.numBlockM
    (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
      ntilesNextPow2 schedHist schedScatter schedSwiz).2.ntiles
    x r topkIds symm reach w host bufs hgrid hntp_mem hroute hgather gsrc

/-- **Whole-launch composition into post-#1432 `Consumer.consumer_barrier_launch` (ZERO
`SwizzlePerm` premise)**: sits **beside** `Consumer.consumer_barrier_launch` and
`RoutingKernels.routing_to_consumer_barrier_launch`, discharging `RoutingTables` and `ntiles_pad`
directly from Part 1 + Part 2 (`runRoutingAndSwizzle`). -/
theorem routing_swizzle_to_consumer_barrier_launch (σ₀ : DistState) (rank : Rank)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat) (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hvalid : ValidTopkIds cfg topkIds)
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg topkIds ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1) schedSwiz)
    (hsorted_mem : tbl (σ₀.view (gridAgent rank 0)) sorted =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter schedSwiz).1)
    (htiled_mem : tbl (σ₀.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter schedSwiz).2.tiledM)
    (hexperts_mem : tbl (σ₀.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter schedSwiz).2.expertIds)
    (hntp_mem : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 =
      ((runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter schedSwiz).2.ntiles : Int))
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
  obtain ⟨hnt, hroute⟩ :=
    routing_swizzle_discharges_routingTables cfg topkIds staleSorted staleSwiz swizRank localTpSize
      ntilesNextPow2 schedHist schedScatter schedSwiz hvalid hswizRank hposL hdvd hpow2 hHist
      hScatter hSwiz
  rw [← hsorted_mem, ← htiled_mem, ← hexperts_mem] at hroute
  exact consumer_barrier_launch σ₀ rank (cfg.toShape K bk posBk) a b c bar sorted experts tiled
    segS segE ntiles cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn cfg.numBlockM
    (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
      ntilesNextPow2 schedHist schedScatter schedSwiz).2.ntiles
    x r topkIds symm reach w host bufs hgrid hntp_mem hroute hgather gsrc

/-- **Full Part 1 + Part 2 atomic-order independence of consumer output**: for ANY two Part 1
schedule pairs `(schedHist₁, schedScatter₁)` / `(schedHist₂, schedScatter₂)` AND ANY two Part 2
swizzle atomic schedules `schedSwiz₁` / `schedSwiz₂` (even on different swizzle ranks
`swizRank₁, swizRank₂`), both launches are DRF and complete, and EVERY complete run writes the
exact same FP16 output cell at every `(t, n)`. -/
theorem swizzle_atomic_order_independent_consumer_output
    (σ₁ σ₂ : DistState) (rank : Rank)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (a b c sorted experts tiled ntiles : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat)
    (staleSorted₁ staleSorted₂ : Nat → Int)
    (staleSwiz₁ staleSwiz₂ : SwizzleStale)
    (swizRank₁ swizRank₂ localTpSize ntilesNextPow2 : Nat)
    (schedHist₁ schedScatter₁ schedHist₂ schedScatter₂ : List (Fin cfg.M))
    (schedSwiz₁ : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted₁ schedHist₁ schedScatter₁).1)))
    (schedSwiz₂ : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted₂ schedHist₂ schedScatter₂).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hvalid : ValidTopkIds cfg topkIds)
    (hswizRank₁ : swizRank₁ < cfg.tpSize) (hswizRank₂ : swizRank₂ < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg topkIds ≤ ntilesNextPow2)
    (hHist₁ : IsAtomicSchedule cfg.M schedHist₁) (hScatter₁ : IsAtomicSchedule cfg.M schedScatter₁)
    (hHist₂ : IsAtomicSchedule cfg.M schedHist₂) (hScatter₂ : IsAtomicSchedule cfg.M schedScatter₂)
    (hSwiz₁ : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted₁ schedHist₁ schedScatter₁).1) schedSwiz₁)
    (hSwiz₂ : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted₂ schedHist₂ schedScatter₂).1) schedSwiz₂)
    (hsorted₁ : tbl (σ₁.view (gridAgent rank 0)) sorted =
      (runRoutingAndSwizzle cfg topkIds staleSorted₁ staleSwiz₁ swizRank₁ localTpSize
        ntilesNextPow2 schedHist₁ schedScatter₁ schedSwiz₁).1)
    (htiled₁ : tbl (σ₁.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzle cfg topkIds staleSorted₁ staleSwiz₁ swizRank₁ localTpSize
        ntilesNextPow2 schedHist₁ schedScatter₁ schedSwiz₁).2.tiledM)
    (hexperts₁ : tbl (σ₁.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzle cfg topkIds staleSorted₁ staleSwiz₁ swizRank₁ localTpSize
        ntilesNextPow2 schedHist₁ schedScatter₁ schedSwiz₁).2.expertIds)
    (hntp₁ : tbl (σ₁.view (gridAgent rank 0)) ntiles 0 =
      ((runRoutingAndSwizzle cfg topkIds staleSorted₁ staleSwiz₁ swizRank₁ localTpSize
        ntilesNextPow2 schedHist₁ schedScatter₁ schedSwiz₁).2.ntiles : Int))
    (hsorted₂ : tbl (σ₂.view (gridAgent rank 0)) sorted =
      (runRoutingAndSwizzle cfg topkIds staleSorted₂ staleSwiz₂ swizRank₂ localTpSize
        ntilesNextPow2 schedHist₂ schedScatter₂ schedSwiz₂).1)
    (htiled₂ : tbl (σ₂.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzle cfg topkIds staleSorted₂ staleSwiz₂ swizRank₂ localTpSize
        ntilesNextPow2 schedHist₂ schedScatter₂ schedSwiz₂).2.tiledM)
    (hexperts₂ : tbl (σ₂.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzle cfg topkIds staleSorted₂ staleSwiz₂ swizRank₂ localTpSize
        ntilesNextPow2 schedHist₂ schedScatter₂ schedSwiz₂).2.expertIds)
    (hntp₂ : tbl (σ₂.view (gridAgent rank 0)) ntiles 0 =
      ((runRoutingAndSwizzle cfg topkIds staleSorted₂ staleSwiz₂ swizRank₂ localTpSize
        ntilesNextPow2 schedHist₂ schedScatter₂ schedSwiz₂).2.ntiles : Int))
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
    routing_swizzle_to_consumer_launch σ₁ rank cfg K bk posBk a b c sorted experts tiled ntiles
      BN G N sam sak sbe sbk sbn scm scn topkIds staleSorted₁ staleSwiz₁ swizRank₁ localTpSize
      ntilesNextPow2 schedHist₁ schedScatter₁ schedSwiz₁ x r symm reach w
      hvalid hswizRank₁ hposL hdvd hpow2 hHist₁ hScatter₁ hSwiz₁ hsorted₁ htiled₁ hexperts₁ hntp₁
      host bufs hgrid₁ hgather₁ gsrc
  obtain ⟨-, hDRF₂, -, hImpl₂, -, hComp₂⟩ :=
    routing_swizzle_to_consumer_launch σ₂ rank cfg K bk posBk a b c sorted experts tiled ntiles
      BN G N sam sak sbe sbk sbn scm scn topkIds staleSorted₂ staleSwiz₂ swizRank₂ localTpSize
      ntilesNextPow2 schedHist₂ schedScatter₂ schedSwiz₂ x r symm reach w
      hvalid hswizRank₂ hposL hdvd hpow2 hHist₂ hScatter₂ hSwiz₂ hsorted₂ htiled₂ hexperts₂ hntp₂
      host bufs hgrid₂ hgather₂ gsrc
  refine ⟨hDRF₁, hComp₁, hDRF₂, hComp₂, fun s₁ f₁ hr₁ hd₁ s₂ f₂ hr₂ hd₂ t n hn => ?_⟩
  rw [(hImpl₁.2 s₁ f₁ hr₁ hd₁).1 t n hn, (hImpl₂.2 s₂ f₂ hr₂ hd₂).1 t n hn, hweights]

#axiomsClean routing_swizzle_discharges_routingTables
#axiomsClean routing_swizzle_to_consumer_launch
#axiomsClean routing_swizzle_to_consumer_barrier_launch
#axiomsClean swizzle_atomic_order_independent_consumer_output

/--
info: Trust assumptions used by routing_swizzle_discharges_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_discharges_routingTables

/--
info: Trust assumptions used by routing_swizzle_to_consumer_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_to_consumer_launch

/--
info: Trust assumptions used by routing_swizzle_to_consumer_barrier_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_to_consumer_barrier_launch

/--
info: Trust assumptions used by swizzle_atomic_order_independent_consumer_output:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions swizzle_atomic_order_independent_consumer_output

/-! ## Section 6: Non-vacuous concrete multi-rank / multi-expert / multi-node witnesses -/

/-- Stale pre-kernel swizzle output memory filled with sentinel `77`. -/
def demoSwizStale : SwizzleStale where
  expertIds := fun _ => 77
  tiledM := fun _ => 77
  segmentStart := fun _ => 77
  segmentEnd := fun _ => 77

private theorem demo_part1_ntiles_eq :
    ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 = 3 := by
  decide

/-- Concrete atomic schedule `[0, 1, 2]` for `threadblock_swizzle_ag_moe_kernel` on `demoCfg`. -/
def demoSwizSched : List (Fin (ntilesFrom demoCfg
    (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1)) :=
  [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩]

theorem demoSwizSched_isAtomic :
    IsAtomicSchedule (ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1)
      demoSwizSched := by
  refine ⟨by decide, fun t => ?_⟩
  rcases t with ⟨v, hv⟩
  rw [demo_part1_ntiles_eq] at hv
  interval_cases v <;> simp [demoSwizSched]

/-- Actual Part 1 + Part 2 output on `demoCfg` at `rank = 1`, `LOCAL_TP_SIZE = 2`,
`NTILES_NEXT_POW_OF_2 = 4`. -/
def demoSwizRes : (Nat → Int) × SwizzleOutputs :=
  runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
    demoSchedA demoSchedA demoSwizSched

/-- On `demoCfg` (`rank = 1`), `threadblock_swizzle_ag_moe_kernel` computes a genuine
**non-identity** swizzle `tiled_m = [1, 0, 2]`, `expert_ids = [0, 0, 1]`,
`segment_start = [1, 0, 1]`, `segment_end = [1, 0, 1]`, and `ntiles = 3`! -/
theorem demoSwizRes_vals :
    demoSwizRes.2.ntiles = 3 ∧
    demoSwizRes.2.tiledM 0 = 1 ∧ demoSwizRes.2.tiledM 1 = 0 ∧ demoSwizRes.2.tiledM 2 = 2 ∧
    demoSwizRes.2.expertIds 0 = 0 ∧ demoSwizRes.2.expertIds 1 = 0 ∧ demoSwizRes.2.expertIds 2 = 1 ∧
    demoSwizRes.2.segmentStart 0 = 1 ∧ demoSwizRes.2.segmentStart 1 = 0 ∧ demoSwizRes.2.segmentStart 2 = 1 ∧
    demoSwizRes.2.segmentEnd 0 = 1 ∧ demoSwizRes.2.segmentEnd 1 = 0 ∧ demoSwizRes.2.segmentEnd 2 = 1 := by
  decide

/-- Concrete memory built directly from `runRoutingAndSwizzle` outputs (no hand-crafted `demoTiledM`
or `demoExpertIds`!). -/
def swizMemOf (aFn : Nat → ℝ) (bFn : Nat → ℝ) (sortedTbl : Nat → Int) (swiz : SwizzleOutputs)
    (r : RegionName) (o : Nat) : MemCell :=
  if r = ⟨"a"⟩ then MemCell.of .fp16 (some (aFn o))
  else if r = ⟨"b"⟩ then MemCell.of .fp16 (some (bFn o))
  else if r = tiledR then MemCell.of .int (swiz.tiledM o)
  else if r = sortedR then MemCell.of .int (sortedTbl o)
  else if r = expertsR then MemCell.of .int (swiz.expertIds o)
  else if r = ntilesR then MemCell.of .int (if o = 0 then (swiz.ntiles : Int) else 0)
  else MemCell.real 0

def swizBlockState (numPids : Nat) (aFn : Nat → ℝ) (bFn : Nat → ℝ)
    (sortedTbl : Nat → Int) (swiz : SwizzleOutputs) : BlockState :=
  { (default : BlockState) with
    mem := swizMemOf aFn bFn sortedTbl swiz
    numPids := fun _ => numPids }

private theorem tbl_swizBlockState_sorted (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) :
    tbl (swizBlockState np aFn bFn s sw) sortedR = s := by
  funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, swizBlockState,
    swizMemOf, sortedR, tiledR]

private theorem tbl_swizBlockState_tiled (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) :
    tbl (swizBlockState np aFn bFn s sw) tiledR = sw.tiledM := by
  funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, swizBlockState,
    swizMemOf, tiledR]

private theorem tbl_swizBlockState_experts (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) :
    tbl (swizBlockState np aFn bFn s sw) expertsR = sw.expertIds := by
  funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, swizBlockState,
    swizMemOf, expertsR, tiledR, sortedR]

private theorem tbl_swizBlockState_ntiles (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) :
    tbl (swizBlockState np aFn bFn s sw) ntilesR 0 = (sw.ntiles : Int) := by
  simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, swizBlockState,
    swizMemOf, ntilesR, expertsR, tiledR, sortedR]

private theorem memVal_swizBlockState_a (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) (o : Nat) :
    memVal (swizBlockState np aFn bFn s sw) ⟨"a"⟩ o = aFn o := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, swizBlockState, swizMemOf]; rfl

private theorem memVal_swizBlockState_b (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) (o : Nat) :
    memVal (swizBlockState np aFn bFn s sw) ⟨"b"⟩ o = bFn o := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, swizBlockState, swizMemOf]; rfl

/-- **Concrete Part 1 + Part 2 consumer launch witness on `demoCfg` (`rank = 1`)**:
`threadblock_swizzle_ag_moe_kernel` produces non-identity `tiled_m = [1, 0, 2]` and `ntiles = 3`,
discharging `SwizzlePerm` and `RoutingTables` into signed `consumerLaunch` with exact FP16 readback
`c = [2, 3, 4, 10]`! -/
theorem demo_swizzle_consumer_launch_values
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let st := swizBlockState 3 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      demoSwizRes.1 demoSwizRes.2
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 demoShape.bk 1
      demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0 (3 * ((1 + 1 - 1) / 1)) symm reach w
    demoSwizRes.2.tiledM 0 = 1 ∧ demoSwizRes.2.tiledM 1 = 0 ∧ demoSwizRes.2.tiledM 2 = 2 ∧
    SoundLaunch l ∧ DRF l (DistState.single st) ∧ Completes l (DistState.single st) ∧
    (∀ s f, Run l (l.initial (DistState.single st)) s f → Complete f →
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = MemCell.of .fp16 (some 4) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = MemCell.of .fp16 (some 10)) := by
  intro st l
  have hv : ∀ p, ((DistState.single st).view (gridAgent 0 p)).mem = st.mem := view_single_mem st
  have htbl : tbl ((DistState.single st).view (gridAgent 0 0)) = tbl st := tbl_congr (hv 0)
  let x : RankTensor demoCfg.tpSize (Fin demoCfg.rows × Fin 1) :=
    fun q ik => bufOf st ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
  let pe0' : Fin demoCfg.tpSize := ⟨0, by decide⟩
  obtain ⟨hS, hD, -, hImpl, -, hComp⟩ :=
    routing_swizzle_to_consumer_launch (DistState.single st) 0 demoCfg 1 1 Nat.one_pos
      ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1
      demoTopkIds demoStale demoSwizStale 1 2 4 demoSchedA demoSchedA demoSwizSched
      x pe0' symm reach w
      demoTopkIds_valid (by decide) (by decide) (by decide)
      (by rw [demo_ntilesPad_eq]; decide)
      demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
      (by rw [htbl, tbl_swizBlockState_sorted]; rfl)
      (by rw [htbl, tbl_swizBlockState_tiled]; rfl)
      (by rw [htbl, tbl_swizBlockState_experts]; rfl)
      (by rw [htbl, tbl_swizBlockState_ntiles]; rfl)
      ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
      ⟨by
        intro r hr
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
        rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
       by decide⟩
      (fun _ _ => by change 3 = demoCfg.numBlockM * ((1 + 1 - 1) / 1); decide)
      (by rw [bufOf_congr (hv 0)]; exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0' _)
      gsrc
  refine ⟨demoSwizRes_vals.2.1, demoSwizRes_vals.2.2.1, demoSwizRes_vals.2.2.2.1,
    hS, hD, hComp, fun s f hrf hdf => ?_⟩
  have hcell := (hImpl.2 s f hrf hdf).1
  have hval : ∀ t : Fin (demoCfg.toShape 1 1 Nat.one_pos).M,
      expected (demoCfg.toShape 1 1 Nat.one_pos) x pe0'
      (wOf ((DistState.single st).view (gridAgent 0 0)) ⟨"b"⟩ 1 1 1)
      demoTopkIds t 0 = ((t.val : ℝ) + 2) * (if demoTopkIds t.val = 0 then 1 else 2) := by
    intro t
    rw [wOf_congr (hv 0), expected, gemmSum]
    simp only [show (demoCfg.toShape 1 1 Nat.one_pos).K = 1 from rfl, Finset.range_one,
      Finset.sum_singleton, dif_pos Nat.one_pos]
    have hg : allGather x pe0' ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t, ⟨0, Nat.one_pos⟩) =
        bufOf st ⟨"a"⟩ 1 1 ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t).val 0 :=
      (gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0' (bufOf st ⟨"a"⟩ 1 1)
        ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t) ⟨0, Nat.one_pos⟩).symm
    refine congrArg₂ (· * ·) (hg.trans ?_) ?_
    · simp [st, bufOf, memVal_swizBlockState_a, Shape.tokenRow, RoutingConfig.toShape, demoCfg]
    · simp [st, wOf, memVal_swizBlockState_b]
  refine ⟨?_, ?_, ?_, ?_⟩
  · have := hcell ⟨0, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
  · have := hcell ⟨1, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
  · have := hcell ⟨2, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
  · have := hcell ⟨3, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this

/-- **Concrete Part 1 + Part 2 `barrierLaunch` witness on `demoCfg` (`rank = 1`)**:
connects `runRoutingAndSwizzle` directly into post-#1432 `barrierLaunch` across `__syncthreads()`,
with ZERO `SwizzlePerm` premise and ONLY A20 `d6_fixed_allgather_gathered`. -/
theorem demo_swizzle_barrier_launch_values
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let st := swizBlockState 3 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      demoSwizRes.1 demoSwizRes.2
    let l := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 2 1 demoShape.bk 1 demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0
      (3 * ((1 + 1 - 1) / 1)) symm reach w
    SoundLaunch l ∧ DRF l (DistState.single st) ∧
    (∀ sched f, Run l (l.initial (DistState.single st)) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l (DistState.single st) ∧
    Completes l (DistState.single st) := by
  intro st l
  have hv : ∀ p, ((DistState.single st).view (gridAgent 0 p)).mem = st.mem := view_single_mem st
  have htbl : tbl ((DistState.single st).view (gridAgent 0 0)) = tbl st := tbl_congr (hv 0)
  let x : RankTensor demoCfg.tpSize (Fin demoCfg.rows × Fin 1) :=
    fun q ik => bufOf st ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
  let pe0' : Fin demoCfg.tpSize := ⟨0, by decide⟩
  obtain ⟨hS, hD, hNF, -, hCan, hComp⟩ :=
    routing_swizzle_to_consumer_barrier_launch (DistState.single st) 0 demoCfg 1 1 Nat.one_pos
      ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
      1 1 1 1 1 1 1 1 1 1
      demoTopkIds demoStale demoSwizStale 1 2 4 demoSchedA demoSchedA demoSwizSched
      x pe0' symm reach w
      demoTopkIds_valid (by decide) (by decide) (by decide)
      (by rw [demo_ntilesPad_eq]; decide)
      demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
      (by rw [htbl, tbl_swizBlockState_sorted]; rfl)
      (by rw [htbl, tbl_swizBlockState_tiled]; rfl)
      (by rw [htbl, tbl_swizBlockState_experts]; rfl)
      (by rw [htbl, tbl_swizBlockState_ntiles]; rfl)
      ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
      ⟨by
        intro r hr
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
        rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
       by decide⟩
      (fun _ _ => by change 3 = demoCfg.numBlockM * ((1 + 1 - 1) / 1); decide)
      (by rw [bufOf_congr (hv 0)]; exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0' _)
      gsrc
  exact ⟨hS, hD, hNF, hCan, hComp⟩

/-- Second concrete geometry (`TP = 2, rows = 3, TOPK = 1, M = 6, E = 2, BM = 2`,
`numBlockM = 4`): rank 0 sends 3 tokens to expert 0; rank 1 sends 2 tokens to expert 0 and 1 token
to expert 1. Expert 0 gets 3 tiles (`u = 0, 1, 2`), where BOTH `u = 1` and `u = 2` land in
`(expert = 0, stage = 0)` on `rank = 1`, so two distinct swizzle `atomic_add` schedules produce
two **provably distinct** non-identity `tiled_m` permutations! -/
def swizTwoCfg : RoutingConfig where
  tpSize := 2
  rows := 3
  topk := 1
  numExperts := 2
  tileSizeM := 2
  posTp := by decide
  posRows := by decide
  posTopk := by decide
  posExperts := by decide
  posTile := by decide

def swizTwoTopkIds : Nat → Nat := fun t => if t = 5 then 1 else 0

theorem swizTwoTopkIds_valid : ValidTopkIds swizTwoCfg swizTwoTopkIds := by
  intro t ht
  simp only [swizTwoCfg, RoutingConfig.M] at ht
  simp only [swizTwoTopkIds, swizTwoCfg]
  split_ifs <;> omega

def swizTwoPart1Sched : List (Fin swizTwoCfg.M) :=
  [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩, ⟨5, by decide⟩]

theorem swizTwoPart1Sched_isAtomic : IsAtomicSchedule swizTwoCfg.M swizTwoPart1Sched := by
  refine ⟨by decide, fun t => ?_⟩
  rcases t with ⟨v, hv⟩
  have hv6 : v < 6 := hv
  interval_cases v <;> simp [swizTwoPart1Sched]

theorem swizTwo_ntilesPad_eq : ntilesPad swizTwoCfg swizTwoTopkIds = 4 := by decide

private theorem swizTwo_part1_ntiles_eq :
    ntilesFrom swizTwoCfg
      (runCalcSortedGatherIndex swizTwoCfg swizTwoTopkIds demoStale swizTwoPart1Sched swizTwoPart1Sched).1 = 4 := by
  decide

/-- First swizzle atomic schedule (`u = 1` wins `atomic_add` before `u = 2`). -/
def swizTwoSchedA : List (Fin (ntilesFrom swizTwoCfg
    (runCalcSortedGatherIndex swizTwoCfg swizTwoTopkIds demoStale swizTwoPart1Sched swizTwoPart1Sched).1)) :=
  [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩]

/-- Second swizzle atomic schedule (`u = 2` wins `atomic_add` before `u = 1`). -/
def swizTwoSchedB : List (Fin (ntilesFrom swizTwoCfg
    (runCalcSortedGatherIndex swizTwoCfg swizTwoTopkIds demoStale swizTwoPart1Sched swizTwoPart1Sched).1)) :=
  [⟨0, by decide⟩, ⟨2, by decide⟩, ⟨1, by decide⟩, ⟨3, by decide⟩]

theorem swizTwoSchedA_isAtomic :
    IsAtomicSchedule (ntilesFrom swizTwoCfg
      (runCalcSortedGatherIndex swizTwoCfg swizTwoTopkIds demoStale swizTwoPart1Sched swizTwoPart1Sched).1)
      swizTwoSchedA := by
  refine ⟨by decide, fun t => ?_⟩
  rcases t with ⟨v, hv⟩
  rw [swizTwo_part1_ntiles_eq] at hv
  interval_cases v <;> simp [swizTwoSchedA]

theorem swizTwoSchedB_isAtomic :
    IsAtomicSchedule (ntilesFrom swizTwoCfg
      (runCalcSortedGatherIndex swizTwoCfg swizTwoTopkIds demoStale swizTwoPart1Sched swizTwoPart1Sched).1)
      swizTwoSchedB := by
  refine ⟨by decide, fun t => ?_⟩
  rcases t with ⟨v, hv⟩
  rw [swizTwo_part1_ntiles_eq] at hv
  interval_cases v <;> simp [swizTwoSchedB]

def swizTwoResA : (Nat → Int) × SwizzleOutputs :=
  runRoutingAndSwizzle swizTwoCfg swizTwoTopkIds demoStale demoSwizStale 1 2 4
    swizTwoPart1Sched swizTwoPart1Sched swizTwoSchedA

def swizTwoResB : (Nat → Int) × SwizzleOutputs :=
  runRoutingAndSwizzle swizTwoCfg swizTwoTopkIds demoStale demoSwizStale 1 2 4
    swizTwoPart1Sched swizTwoPart1Sched swizTwoSchedB

theorem swizTwoResA_vals :
    swizTwoResA.2.ntiles = 4 ∧
    swizTwoResA.2.tiledM 0 = 1 ∧ swizTwoResA.2.tiledM 1 = 2 ∧
    swizTwoResA.2.tiledM 2 = 0 ∧ swizTwoResA.2.tiledM 3 = 3 := by
  decide

theorem swizTwoResB_vals :
    swizTwoResB.2.ntiles = 4 ∧
    swizTwoResB.2.tiledM 0 = 2 ∧ swizTwoResB.2.tiledM 1 = 1 ∧
    swizTwoResB.2.tiledM 2 = 0 ∧ swizTwoResB.2.tiledM 3 = 3 := by
  decide

theorem swizTwoTiledM_ne : swizTwoResA.2.tiledM ≠ swizTwoResB.2.tiledM := by
  intro h
  have h0 := congrFun h 0
  rw [swizTwoResA_vals.2.1, swizTwoResB_vals.2.1] at h0
  omega

def swizTwoShape : Shape := swizTwoCfg.toShape 1 1 (by decide)

/-- **Two distinct swizzle atomic schedules produce distinct `tiled_m` permutations (`[1, 2, 0, 3]`
vs `[2, 1, 0, 3]`) that BOTH discharge `RoutingTables` and write identical consumer outputs
`[2, 3, 4, 5, 6, 14]`!** -/
theorem swizzle_two_atomic_orders_distinct_tiledM_same_output
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let stA := swizBlockState 4 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      swizTwoResA.1 swizTwoResA.2
    let stB := swizBlockState 4 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      swizTwoResB.1 swizTwoResB.2
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 swizTwoShape.bk 1
      swizTwoShape.topk swizTwoShape.M 1 swizTwoShape.K 1 1 1 1 1 1 1 0 (4 * ((1 + 1 - 1) / 1))
      symm reach w
    swizTwoResA.2.tiledM ≠ swizTwoResB.2.tiledM ∧
    DRF l (DistState.single stA) ∧ Completes l (DistState.single stA) ∧
    DRF l (DistState.single stB) ∧ Completes l (DistState.single stB) ∧
    (∀ sA fA, Run l (l.initial (DistState.single stA)) sA fA → Complete fA →
      ∀ sB fB, Run l (l.initial (DistState.single stB)) sB fB → Complete fB →
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        fA.mem.cell ⟨.global 0, ⟨"c"⟩, 5⟩ = MemCell.of .fp16 (some 14) ∧
        ∀ t : Fin 6, fA.mem.cell ⟨.global 0, ⟨"c"⟩, t.val⟩ = fB.mem.cell ⟨.global 0, ⟨"c"⟩, t.val⟩) := by
  intro stA stB l
  have hvA : ∀ p, ((DistState.single stA).view (gridAgent 0 p)).mem = stA.mem := view_single_mem stA
  have hvB : ∀ p, ((DistState.single stB).view (gridAgent 0 p)).mem = stB.mem := view_single_mem stB
  have htblA : tbl ((DistState.single stA).view (gridAgent 0 0)) = tbl stA := tbl_congr (hvA 0)
  have htblB : tbl ((DistState.single stB).view (gridAgent 0 0)) = tbl stB := tbl_congr (hvB 0)
  let x : RankTensor swizTwoCfg.tpSize (Fin swizTwoCfg.rows × Fin 1) :=
    fun q ik => bufOf stA ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
  let pe0' : Fin swizTwoCfg.tpSize := ⟨0, by decide⟩
  have hbufAB : bufOf stA ⟨"a"⟩ 1 1 = bufOf stB ⟨"a"⟩ 1 1 := by
    funext i j; simp [stA, stB, bufOf, memVal_swizBlockState_a]
  have hwAB : wOf ((DistState.single stA).view (gridAgent 0 0)) ⟨"b"⟩ 1 1 1 =
      wOf ((DistState.single stB).view (gridAgent 0 0)) ⟨"b"⟩ 1 1 1 := by
    rw [wOf_congr (hvA 0), wOf_congr (hvB 0)]
    funext e k n; simp [stA, stB, wOf, memVal_swizBlockState_b]
  obtain ⟨-, hDA, -, hImplA, -, hCA⟩ :=
    routing_swizzle_to_consumer_launch (DistState.single stA) 0 swizTwoCfg 1 1 Nat.one_pos
      ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1
      swizTwoTopkIds demoStale demoSwizStale 1 2 4 swizTwoPart1Sched swizTwoPart1Sched swizTwoSchedA
      x pe0' symm reach w
      swizTwoTopkIds_valid (by decide) (by decide) (by decide)
      (by rw [swizTwo_ntilesPad_eq])
      swizTwoPart1Sched_isAtomic swizTwoPart1Sched_isAtomic swizTwoSchedA_isAtomic
      (by rw [htblA, tbl_swizBlockState_sorted]; rfl)
      (by rw [htblA, tbl_swizBlockState_tiled]; rfl)
      (by rw [htblA, tbl_swizBlockState_experts]; rfl)
      (by rw [htblA, tbl_swizBlockState_ntiles]; rfl)
      ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
      ⟨by
        intro r hr
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
        rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
       by decide⟩
      (fun _ _ => by change 4 = swizTwoCfg.numBlockM * ((1 + 1 - 1) / 1); decide)
      (by rw [bufOf_congr (hvA 0)]; exact gathered_of_buf (swizTwoCfg.toShape 1 1 Nat.one_pos) pe0' _)
      gsrc
  obtain ⟨-, hDB, -, hImplB, -, hCB⟩ :=
    routing_swizzle_to_consumer_launch (DistState.single stB) 0 swizTwoCfg 1 1 Nat.one_pos
      ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1
      swizTwoTopkIds demoStale demoSwizStale 1 2 4 swizTwoPart1Sched swizTwoPart1Sched swizTwoSchedB
      x pe0' symm reach w
      swizTwoTopkIds_valid (by decide) (by decide) (by decide)
      (by rw [swizTwo_ntilesPad_eq])
      swizTwoPart1Sched_isAtomic swizTwoPart1Sched_isAtomic swizTwoSchedB_isAtomic
      (by rw [htblB, tbl_swizBlockState_sorted]; rfl)
      (by rw [htblB, tbl_swizBlockState_tiled]; rfl)
      (by rw [htblB, tbl_swizBlockState_experts]; rfl)
      (by rw [htblB, tbl_swizBlockState_ntiles]; rfl)
      ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
      ⟨by
        intro r hr
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
        rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
       by decide⟩
      (fun _ _ => by change 4 = swizTwoCfg.numBlockM * ((1 + 1 - 1) / 1); decide)
      (by rw [bufOf_congr (hvB 0), ← hbufAB]; exact gathered_of_buf (swizTwoCfg.toShape 1 1 Nat.one_pos) pe0' _)
      gsrc
  refine ⟨swizTwoTiledM_ne, hDA, hCA, hDB, hCB, fun sA fA hrA hdA sB fB hrB hdB => ?_⟩
  have hcellA := (hImplA.2 sA fA hrA hdA).1
  have hcellB := (hImplB.2 sB fB hrB hdB).1
  have hvalA : ∀ t : Fin (swizTwoCfg.toShape 1 1 Nat.one_pos).M,
      expected (swizTwoCfg.toShape 1 1 Nat.one_pos) x pe0'
      (wOf ((DistState.single stA).view (gridAgent 0 0)) ⟨"b"⟩ 1 1 1)
      swizTwoTopkIds t 0 = ((t.val : ℝ) + 2) * (if swizTwoTopkIds t.val = 0 then 1 else 2) := by
    intro t
    rw [wOf_congr (hvA 0), expected, gemmSum]
    simp only [show (swizTwoCfg.toShape 1 1 Nat.one_pos).K = 1 from rfl, Finset.range_one,
      Finset.sum_singleton, dif_pos Nat.one_pos]
    have hg : allGather x pe0' ((swizTwoCfg.toShape 1 1 Nat.one_pos).tokenRow t, ⟨0, Nat.one_pos⟩) =
        bufOf stA ⟨"a"⟩ 1 1 ((swizTwoCfg.toShape 1 1 Nat.one_pos).tokenRow t).val 0 :=
      (gathered_of_buf (swizTwoCfg.toShape 1 1 Nat.one_pos) pe0' (bufOf stA ⟨"a"⟩ 1 1)
        ((swizTwoCfg.toShape 1 1 Nat.one_pos).tokenRow t) ⟨0, Nat.one_pos⟩).symm
    refine congrArg₂ (· * ·) (hg.trans ?_) ?_
    · simp [stA, bufOf, memVal_swizBlockState_a, Shape.tokenRow, RoutingConfig.toShape, swizTwoCfg]
    · simp [stA, wOf, memVal_swizBlockState_b]
  refine ⟨?_, ?_, fun t => ?_⟩
  · have := hcellA ⟨0, by decide⟩ 0 (by decide); rw [hvalA] at this; norm_num [swizTwoTopkIds] at this; exact this
  · have := hcellA ⟨5, by decide⟩ 0 (by decide); rw [hvalA] at this; norm_num [swizTwoTopkIds] at this; exact this
  · have hA := hcellA ⟨t.val, t.isLt⟩ 0 (by decide)
    have hB := hcellB ⟨t.val, t.isLt⟩ 0 (by decide)
    simp only [Nat.mul_one, Nat.zero_mul, Nat.add_zero] at hA hB
    rw [hA, hB, hwAB]

/-- Multi-node geometry (`TP = 4, LOCAL_TP = 2` — 2 nodes × 2 local ranks, `rows = 2`, `M = 8`,
`E = 2`, `BM = 2`, `rank = 3`), exercising `segment_to_stage` across nodes under `Int.tmod`. -/
def multiNodeCfg : RoutingConfig where
  tpSize := 4
  rows := 2
  topk := 1
  numExperts := 2
  tileSizeM := 2
  posTp := by decide
  posRows := by decide
  posTopk := by decide
  posExperts := by decide
  posTile := by decide

def multiNodeTopkIds : Nat → Nat := fun t => if t % 2 = 0 then 0 else 1

theorem multiNodeTopkIds_valid : ValidTopkIds multiNodeCfg multiNodeTopkIds := by
  intro t _
  simp only [multiNodeTopkIds, multiNodeCfg]
  split_ifs <;> omega

/-- Multi-node discharge: `TP = 4, LOCAL_TP = 2, rank = 3` discharges `SwizzlePerm`,
`ntiles = 4 ≤ 5 = numBlockM`, and `RoutingTables` with zero trust assumptions! -/
theorem swizzle_multinode_discharge :
    let schedP1 := (List.finRange multiNodeCfg.M)
    let schedP2 := List.finRange (ntilesFrom multiNodeCfg
      (runCalcSortedGatherIndex multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1).1)
    let res := runRoutingAndSwizzle multiNodeCfg multiNodeTopkIds demoStale demoSwizStale 3 2 8
      schedP1 schedP1 schedP2
    res.2.ntiles = 4 ∧
    SwizzlePerm 4 (preExpertOfTile multiNodeCfg multiNodeTopkIds) res.2.tiledM res.2.expertIds ∧
    RoutingTables multiNodeCfg.M multiNodeCfg.tileSizeM 4 multiNodeCfg.numBlockM
      res.2.tiledM res.1 res.2.expertIds multiNodeTopkIds := by
  intro schedP1 schedP2 res
  have hP1 : IsAtomicSchedule multiNodeCfg.M schedP1 :=
    ⟨List.nodup_finRange _, fun t => List.mem_finRange t⟩
  have hP2 : IsAtomicSchedule _ schedP2 :=
    ⟨List.nodup_finRange _, fun t => List.mem_finRange t⟩
  have hnt4 : ntilesPad multiNodeCfg multiNodeTopkIds = 4 := by decide
  obtain ⟨hnt, hrt⟩ :=
    routing_swizzle_discharges_routingTables multiNodeCfg multiNodeTopkIds demoStale demoSwizStale
      3 2 8 schedP1 schedP1 schedP2 multiNodeTopkIds_valid (by decide) (by decide) (by decide)
      (by rw [hnt4]; decide) hP1 hP1 hP2
  have hnt_eq4 : res.2.ntiles = 4 := hnt.trans hnt4
  -- Extract `SwizzlePerm` directly from `threadblockSwizzle_discharges_swizzlePerm`.
  obtain ⟨hcnt, -, -⟩ :=
    calcSortedGatherIndex_order_independent multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1
      multiNodeTopkIds_valid hP1 hP1
  have hhist_eq : (runCalcSortedGatherIndex multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1).1 =
      countBucket multiNodeCfg multiNodeTopkIds := funext fun r => funext fun e => hcnt r e
  have hswiz : SwizzlePerm 4 (preExpertOfTile multiNodeCfg multiNodeTopkIds)
      res.2.tiledM res.2.expertIds := by
    have hsw := threadblockSwizzle_discharges_swizzlePerm multiNodeCfg multiNodeTopkIds 3 2 8
      demoSwizStale (List.finRange _) multiNodeTopkIds_valid (by decide) (by decide) (by decide)
      (by rw [hnt4]; decide) ⟨List.nodup_finRange _, fun t => List.mem_finRange t⟩
    rw [hnt4] at hsw
    have hres_eq : res.2 = runThreadblockSwizzle multiNodeCfg (countBucket multiNodeCfg multiNodeTopkIds)
        3 2 8 demoSwizStale (List.finRange _) := by
      change runThreadblockSwizzle multiNodeCfg _ 3 2 8 demoSwizStale (List.finRange _) = _
      generalize h1 : (runCalcSortedGatherIndex multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1).1 = hh
      rw [h1] at hhist_eq
      subst hhist_eq
      rfl
    rw [hres_eq]
    exact hsw.2.2.1
  rw [hnt_eq4] at hrt
  exact ⟨hnt_eq4, hswiz, hrt⟩

#axiomsClean demo_swizzle_consumer_launch_values
#axiomsClean demo_swizzle_barrier_launch_values
#axiomsClean swizzle_two_atomic_orders_distinct_tiledM_same_output
#axiomsClean swizzle_multinode_discharge

/--
info: Trust assumptions used by demo_swizzle_consumer_launch_values:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_swizzle_consumer_launch_values

/--
info: Trust assumptions used by demo_swizzle_barrier_launch_values:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_swizzle_barrier_launch_values

/--
info: Trust assumptions used by swizzle_two_atomic_orders_distinct_tiledM_same_output:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions swizzle_two_atomic_orders_distinct_tiledM_same_output

/--
info: Trust assumptions used by swizzle_multinode_discharge:
  none
-/
#guard_msgs in
#print_trust_assumptions swizzle_multinode_discharge

/-! ## Section 7: Load-bearing must-fail negative controls -/

/-- **Must-fail negative 1 (truncated `NTILES_NEXT_POW_OF_2 < ntilesPad`)**: matches the exact
lane-truncation hazard documented in `allgather_group_gemm_fixed.py:231-237`. With
`NTILES_NEXT_POW_OF_2 = 2 < 3 = ntilesPad`, tile `u = 2` (expert 1's tile) is dropped, leaving
output slot `pm = 2` at stale `77`, which refutes BOTH `SwizzlePerm` AND `RoutingTables`! -/
theorem truncated_ntiles_pow2_fails :
    let resBad := runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2 2
      demoSchedA demoSchedA demoSwizSched
    resBad.2.tiledM 2 = 77 ∧
    ¬ SwizzlePerm 3 (preExpertOfTile demoCfg demoTopkIds) resBad.2.tiledM resBad.2.expertIds ∧
    ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
        resBad.2.tiledM resBad.1 resBad.2.expertIds demoTopkIds := by
  intro resBad
  have h77 : resBad.2.tiledM 2 = 77 := by decide
  refine ⟨h77, ?_, ?_⟩
  · rintro ⟨perm, htiled, -⟩
    have h2 := htiled 2 (by decide)
    rw [h77] at h2
    have hlt := (perm ⟨2, by decide⟩).isLt
    omega
  · intro hrt
    obtain ⟨⟨pm, i⟩, ⟨hpm, hi, hval⟩, -⟩ := hrt.cover 3 (by decide)
    have hpm3 : pm < 3 := hpm
    have hi2 : i < 2 := hi
    have htm : resBad.2.tiledM 0 = 1 ∧ resBad.2.tiledM 1 = 0 ∧ resBad.2.tiledM 2 = 77 := by decide
    have hvals : resBad.1 0 = 0 ∧ resBad.1 1 = 1 ∧ resBad.1 2 = 2 ∧ resBad.1 3 = -1 ∧
        resBad.1 154 = 99 ∧ resBad.1 155 = 99 := by decide
    interval_cases pm <;> interval_cases i <;>
      simp [demoCfg, htm.1, htm.2.1, htm.2.2, hvals.1, hvals.2.1, hvals.2.2.1, hvals.2.2.2.1,
        hvals.2.2.2.2.1, hvals.2.2.2.2.2] at hval

/-- **Must-fail negative 2 (non-atomic duplicate stage slot collision)**: if a non-atomic increment
at L183 hands `off_in_expert_in_stage = 0` to BOTH tile `u = 1` and tile `u = 2` in bucket
`(expert = 0, stage = 0)` on `swizTwoCfg` (so tile `2` overwrites tile `1` at `pm = 0`, leaving
`pm = 1` stale at `77`), then BOTH `SwizzlePerm` AND `RoutingTables` FAIL! -/
theorem non_atomic_stage_collision_fails :
    let tiledBad : Nat → Int := fun pm =>
      if pm = 0 then 2 else if pm = 1 then 77 else swizTwoResA.2.tiledM pm
    let expBad : Nat → Int := fun pm =>
      if pm = 1 then 77 else swizTwoResA.2.expertIds pm
    ¬ SwizzlePerm 4 (preExpertOfTile swizTwoCfg swizTwoTopkIds) tiledBad expBad ∧
    ¬ RoutingTables swizTwoCfg.M swizTwoCfg.tileSizeM 4 swizTwoCfg.numBlockM
        tiledBad swizTwoResA.1 expBad swizTwoTopkIds := by
  intro tiledBad expBad
  refine ⟨?_, ?_⟩
  · rintro ⟨perm, htiled, -⟩
    have h1 := htiled 1 (by decide)
    simp [tiledBad] at h1
    have hlt := (perm ⟨1, by decide⟩).isLt
    omega
  · intro hrt
    -- Tile 1 holds slots 2 and 3; with tile 1 overwritten, slot 2 is lost from all running tiles!
    obtain ⟨⟨pm, i⟩, ⟨hpm, hi, hval⟩, -⟩ := hrt.cover 2 (by decide)
    have hpm4 : pm < 4 := hpm
    have hi2 : i < 2 := hi
    have htm : tiledBad 0 = 2 ∧ tiledBad 1 = 77 ∧ tiledBad 2 = 0 ∧ tiledBad 3 = 3 := by decide
    have hvals : swizTwoResA.1 0 = 0 ∧ swizTwoResA.1 1 = 1 ∧ swizTwoResA.1 4 = 4 ∧
        swizTwoResA.1 5 = -1 ∧ swizTwoResA.1 6 = 5 ∧ swizTwoResA.1 7 = -1 ∧
        swizTwoResA.1 154 = 99 ∧ swizTwoResA.1 155 = 99 := by decide
    interval_cases pm <;> interval_cases i <;>
      simp [swizTwoCfg, htm.1, htm.2.1, htm.2.2.1, htm.2.2.2,
        hvals.1, hvals.2.1, hvals.2.2.1, hvals.2.2.2.1, hvals.2.2.2.2.1, hvals.2.2.2.2.2.1,
        hvals.2.2.2.2.2.2.1, hvals.2.2.2.2.2.2.2] at hval

/-- **Must-fail negative 3 (omitting L181 zero-init of `ntiles_by_expert_by_stage`)**: starting
Phase C with stale counter `1` instead of `0` shifts every tile's destination upward, leaving
`pm = 0` stale at `77` and refuting BOTH `SwizzlePerm` AND `RoutingTables`! -/
theorem missing_stage_zero_init_fails :
    let out1 := runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA
    let outBad := runThreadblockSwizzleWithInit demoCfg out1.1 1 2 4 demoSwizStale
      (fun _ _ => 1) demoSwizSched
    outBad.tiledM 0 = 77 ∧
    ¬ SwizzlePerm 3 (preExpertOfTile demoCfg demoTopkIds) outBad.tiledM outBad.expertIds ∧
    ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
        outBad.tiledM out1.2.2 outBad.expertIds demoTopkIds := by
  intro out1 outBad
  have h77 : outBad.tiledM 0 = 77 := by decide
  refine ⟨h77, ?_, ?_⟩
  · rintro ⟨perm, htiled, -⟩
    have h0 := htiled 0 (by decide)
    rw [h77] at h0
    have hlt := (perm ⟨0, by decide⟩).isLt
    omega
  · intro hrt
    obtain ⟨⟨pm, i⟩, ⟨hpm, hi, hval⟩, -⟩ := hrt.cover 0 (by decide)
    have hpm3 : pm < 3 := hpm
    have hi2 : i < 2 := hi
    have htm : outBad.tiledM 0 = 77 ∧ outBad.tiledM 1 = 1 ∧ outBad.tiledM 2 = 77 := by decide
    have hvals : out1.2.2 2 = 2 ∧ out1.2.2 3 = -1 ∧
        out1.2.2 154 = 99 ∧ out1.2.2 155 = 99 := by decide
    interval_cases pm <;> interval_cases i <;>
      simp [demoCfg, htm.1, htm.2.1, htm.2.2, hvals.1, hvals.2.1, hvals.2.2.1, hvals.2.2.2] at hval

/-- **Must-fail negative 4 (wrong `ntiles_ptr` value)**: both an under-reported `ntiles = 2`
(drops expert 1's tile) and an over-reported `ntiles = 4 > numBlockM = 3` (exceeds CTA grid
`pad_le`) refute `RoutingTables`! -/
theorem wrong_ntiles_out_fails_routingTables :
    (¬ RoutingTables demoCfg.M demoCfg.tileSizeM 2 demoCfg.numBlockM
        demoSwizRes.2.tiledM demoSwizRes.1 demoSwizRes.2.expertIds demoTopkIds) ∧
    (¬ RoutingTables demoCfg.M demoCfg.tileSizeM 4 demoCfg.numBlockM
        demoSwizRes.2.tiledM demoSwizRes.1 demoSwizRes.2.expertIds demoTopkIds) := by
  refine ⟨?_, ?_⟩
  · intro hrt
    obtain ⟨⟨pm, i⟩, ⟨hpm, hi, hval⟩, -⟩ := hrt.cover 3 (by decide)
    have hpm2 : pm < 2 := hpm
    have hi2 : i < 2 := hi
    have htm : demoSwizRes.2.tiledM 0 = 1 ∧ demoSwizRes.2.tiledM 1 = 0 := by decide
    have hvals : demoSwizRes.1 0 = 0 ∧ demoSwizRes.1 1 = 1 ∧
        demoSwizRes.1 2 = 2 ∧ demoSwizRes.1 3 = -1 := by decide
    interval_cases pm <;> interval_cases i <;>
      simp [demoCfg, htm.1, htm.2, hvals.1, hvals.2.1, hvals.2.2.1, hvals.2.2.2] at hval
  · intro hrt
    have hle := hrt.pad_le
    have hnum : demoCfg.numBlockM = 3 := by decide
    omega

#axiomsClean truncated_ntiles_pow2_fails
#axiomsClean non_atomic_stage_collision_fails
#axiomsClean missing_stage_zero_init_fails
#axiomsClean wrong_ntiles_out_fails_routingTables

/--
info: Trust assumptions used by truncated_ntiles_pow2_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions truncated_ntiles_pow2_fails

/--
info: Trust assumptions used by non_atomic_stage_collision_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions non_atomic_stage_collision_fails

/--
info: Trust assumptions used by missing_stage_zero_init_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions missing_stage_zero_init_fails

/--
info: Trust assumptions used by wrong_ntiles_out_fails_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions wrong_ntiles_out_fails_routingTables

end VeriTile.Bench.MoeAGGroupGemm.Swizzle
