import bench.dist.moe.allgather_group_gemm.Proofs.RoutingInt32Bridge
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D6 Fixed Consumer: `int32` Two's-Complement No-Overflow Bridge (#2125, DL-71)

Sits **beside** the unchanged signed D6 rows (`Consumer.consumer_launch`, `source_launch_body`)
and the routing-kernel `int32` bridge in `Proofs/RoutingInt32Bridge.lean` (both left unmodified),
closing the `int32` index- and pointer-arithmetic gap for D6's fixed consumer
(`kernel_consumer_m_parallel_scatter_group_gemm`, `FixedConsumer.lean` /
`allgather_group_gemm_fixed.py:559-599`):

1. **Reused `int32` arithmetic (`RoutingInt32Bridge`) + iterated pointer increment (`i32IterAdd`)**:
   - Imports `InInt32`, `wrapI32`, `i32Min`, `i32Max`, `i32Add`, `i32Sub`, `i32Mul`, `i32Div`,
     `i32Mod`, `i32Cdiv`, and their exact-agreement lemmas directly from `Proofs/RoutingInt32Bridge.lean`.
   - Adds `i32IterAdd` to model the K-loop pointer-offset increments (`a_ptrs += BLOCK_SIZE_K * stride_ak`
     and `b_ptrs += BLOCK_SIZE_K * stride_bk`, L591–592) across all `cdiv(K, BLOCK_SIZE_K)` iterations.
2. **Host-domain no-overflow bound (`ConsumerInt32NoOverflow`) and table-range companion (`RoutingTableRange`)**:
   - `ConsumerInt32NoOverflow` states host-checkable inequalities over
     `(g, BM, BN, G, N, sam, sak, sbe, sbk, sbn, scm, scn, nbm, numExperts)` covering every
     `int32` expression in the lowered consumer body: `num_block_n = cdiv(N, BLOCK_SIZE_N)` and
     `npid // num_block_n` (L561–564), `swizzle_2d` intermediates (L521–528, L566),
     `tiled_m * BLOCK_SIZE_M + arange` (L572), `a_ptrs` and its `cdiv(K, BLOCK_SIZE_K)` increments
     (L577, L591), `(pid_n * BLOCK_SIZE_N + arange) % N` (L579), `b_ptrs` and its increments
     (L583, L592), K-loop `cdiv(K, BLOCK_SIZE_K)` and `K - k * BLOCK_SIZE_K` (L586–588), and
     `offs_cn` / `c_ptrs` (L596–597).
   - `RoutingTableRange` records the upper/word bounds on `tiled_m`, `expert_ids`, and
     `sorted_token_ids` that complement `RoutingTables`'s lower bounds; `routing_swizzle_i32_discharges_tableRange`
     discharges both `RoutingTables` and `RoutingTableRange` directly from `runRoutingAndSwizzleI32`.
   - `ConsumerInt32NoOverflow.of_routingInt32NoOverflow` derives every consumer field that follows
     from `RoutingInt32Bridge.Int32NoOverflow` (`token_id_lt`, `M_lt`, `topk_lt`, `BM_lt`,
     `numExperts_lt`) while keeping the independent consumer-side host bounds (`N`, `K`, `BN`, `BK`,
     `G`, grid/swizzle, and A/B/C strides) explicit.
3. **Explicit `int32` consumer model (`consumerIndicesI32`) & exact agreement (`consumerIndices_int32_exact`)**:
   - Models every intermediate in `topStmts`, `preStmts`, and `postStmts` in signed 32-bit
     two's-complement arithmetic.
   - `consumerIndices_int32_exact` proves that under `ConsumerInt32NoOverflow`, `HostLaunch`,
     `RoutingTables`, and `RoutingTableRange`, every intermediate lies in `[-2^31, 2^31 - 1]` and
     equals the unbounded `Int` value for every `pid < gridSize`, every lane `(i, j, jk)`, and
     every K-loop step `iter ≤ cdiv(K, BLOCK_SIZE_K)`, where `a_ptrs` and `c_ptrs` offsets are
     covered on slot (`0 ≤ offs_token < M`) and `-1` padded lanes (and composed with the routing
     kernels via `routing_swizzle_i32_consumerIndices_exact`, every lane is covered).
   - `consumerIndices_int32_matches_lowered` links these `Int` values directly to the lowered
     `Fixed.kernel` via existing `source_top`, `source_pre`, `source_post`, `top_run`, `pre_run`,
     `step_advance`, `ev_kRest`, and `consumer_tile` (without changing any signed definition).
4. **Non-vacuous concrete witnesses & sharp boundary counterexamples**:
   - `fixture_consumerIndices_int32_witness`: proves the `launch_instance` / `cta_instance` /
     Lane-fixture geometry (two PEs, `ntiles_pad = 2`) satisfies `ConsumerInt32NoOverflow` and
     checks concrete readback values matching `cta_instance`'s C store at offset `1`.
   - `demo_routing_consumer_int32_witness`: discharges `ConsumerInt32NoOverflow` from
     `Int32NoOverflow demoCfg 2 4` and checks both valid and `-1`-padded lanes of `demoI32Res`.
   - Sharp boundary pair (`boundary_below_c_offset_exact` at `N = 2^30`, exact `2^31 - 1` vs
     `overflow_c_offset_add_wraps_negative` at `N = 2^30 + 1`, wrapping to `-2^31`) plus
     `overflow_c_row_mul_wraps_negative` (`offs_token * stride_cm` wrapping to `-2^31` on
     contiguous `c`), `overflow_a_kstep_wraps_negative`, `overflow_b_expert_wraps_negative`, and
     `overflow_swizzle_group_wraps_negative`. The model computes the sum of the offsets in
     `a_ptr + X + Y`, `c_ptr + X + Y`, and the loop-carried `a_ptrs`/`b_ptrs` increments in
     `int32`, which covers lowerings that combine nested pointer offsets. A lowering that adds
     each `int32` offset to a 64-bit pointer separately never forms these sums, so
     `overflow_c_offset_add_wraps_negative` and `overflow_a_kstep_wraps_negative` show wrapping in
     the model only. `overflow_c_row_mul_wraps_negative`, `overflow_b_expert_wraps_negative`, and
     `overflow_swizzle_group_wraps_negative` are single `int32` products and wrap in any lowering.

### Boundaries
This bridge connects the explicit `int32` two's-complement model `consumerIndicesI32` to the
unbounded `Int` expressions of the lowered `Fixed.kernel` (`topStmts`, `preStmts`, `postStmts`).
Registers exposed by `top_run`, `pre_run`, `step_advance`, `ev_kRest`, and `consumer_tile`
(`pid_m`, `pid_n`, `topCond`, `offs_be`, `offs_k`, `offs_bn`, `offs_token`, `token_mask`,
`a_ptrs`, `b_ptrs` via `postStmts[0]`, `kStop`, `kRest`, and the C store address `cOff` /
`consumer_tile`) are linked directly; internal registers not returned in `top_run`/`pre_run`/`post_run`'s
postconditions (`num_block_n`, `num_block_m`, `vt_helper_3..8`, `tiled_m`, `offs_token_id`,
`offs_cn`) match the statement lists `topStmts`/`preStmts`/`postStmts` checked by `rfl` in
`source_top`/`source_pre`/`source_post`. -/

namespace VeriTile.Bench.MoeAGGroupGemm.ConsumerInt32Bridge

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle
open VeriTile.Bench.MoeAGGroupGemm.Int32Bridge

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## Section 1: Iterated `int32` pointer-offset addition -/

/-- Iterated signed 32-bit wrapping addition `init + step + ... + step` (`n` times), modelling
`a_ptrs += BLOCK_SIZE_K * stride_ak` and `b_ptrs += BLOCK_SIZE_K * stride_bk` (L591–592). -/
def i32IterAdd (init step : Int) : Nat → Int
  | 0 => init
  | n + 1 => i32Add (i32IterAdd init step n) step

/-- Under `init + n * step < 2^31`, every partial sum `0 ≤ k ≤ n` fits in signed 32-bit `int32`
and `i32IterAdd` equals the exact unbounded `Nat` value. -/
theorem i32IterAdd_eq_nat (init step n : Nat) (hbnd : init + n * step < 2 ^ 31) :
    (∀ k ≤ n, InInt32 ((init + k * step : Nat) : Int)) ∧
    i32IterAdd (init : Int) (step : Int) n = ((init + n * step : Nat) : Int) := by
  induction n with
  | zero =>
    refine ⟨fun k hk => ?_, by simp [i32IterAdd]⟩
    have hk0 : k = 0 := Nat.le_zero.mp hk
    subst hk0
    exact inInt32_ofNat (by simpa using hbnd)
  | succ m ih =>
    have hbnd_m : init + m * step < 2 ^ 31 := by
      have hle : m * step ≤ (m + 1) * step := Nat.mul_le_mul_right step (Nat.le_succ m)
      omega
    obtain ⟨hin_m, heq_m⟩ := ih hbnd_m
    have hstep_in : InInt32 ((init + (m + 1) * step : Nat) : Int) := inInt32_ofNat hbnd
    refine ⟨fun k hk => ?_, ?_⟩
    · by_cases hkm : k ≤ m
      · exact hin_m k hkm
      · have hkeq : k = m + 1 := by omega
        subst hkeq
        exact hstep_in
    · unfold i32IterAdd
      rw [heq_m, i32Add_eq]
      · push_cast; ring
      · have hcast : ((init + m * step : Nat) : Int) + (step : Int) =
            ((init + (m + 1) * step : Nat) : Int) := by push_cast; ring
        rw [hcast]
        exact hstep_in

/-- Iterated `int32` addition from a non-positive starting offset `-base ≤ init ≤ 0` (covering
`0xffffffff` / `-1` padded lanes where `offs_token = -1`): if `-2^31 < init` and every positive
increment sum stays below `2^31`, every partial offset lies in `[-2^31, 2^31 - 1]` and matches
unbounded `Int` arithmetic. -/
theorem i32IterAdd_eq_int (init : Int) (kOff step n : Nat)
    (hlo : -2147483648 < init) (hhi : init ≤ 0)
    (hbnd : kOff + n * step < 2 ^ 31) :
    (∀ k ≤ n, InInt32 (init + ((kOff + k * step : Nat) : Int))) ∧
    i32IterAdd (init + (kOff : Int)) (step : Int) n = init + ((kOff + n * step : Nat) : Int) := by
  induction n with
  | zero =>
    refine ⟨fun k hk => ?_, by simp [i32IterAdd]⟩
    have hk0 : k = 0 := Nat.le_zero.mp hk
    subst hk0
    unfold InInt32 i32Min i32Max
    omega
  | succ m ih =>
    have hbnd_m : kOff + m * step < 2 ^ 31 := by
      have hle : m * step ≤ (m + 1) * step := Nat.mul_le_mul_right step (Nat.le_succ m)
      omega
    obtain ⟨hin_m, heq_m⟩ := ih hbnd_m
    have hstep_in : InInt32 (init + ((kOff + (m + 1) * step : Nat) : Int)) := by
      unfold InInt32 i32Min i32Max
      omega
    refine ⟨fun k hk => ?_, ?_⟩
    · by_cases hkm : k ≤ m
      · exact hin_m k hkm
      · have hkeq : k = m + 1 := by omega
        subst hkeq
        exact hstep_in
    · unfold i32IterAdd
      rw [heq_m, i32Add_eq]
      · push_cast; ring
      · have hcast : init + ((kOff + m * step : Nat) : Int) + (step : Int) =
            init + ((kOff + (m + 1) * step : Nat) : Int) := by push_cast; ring
        rw [hcast]
        exact hstep_in

#axiomsClean i32IterAdd_eq_nat
#axiomsClean i32IterAdd_eq_int

/--
info: Trust assumptions used by i32IterAdd_eq_nat:
  none
-/
#guard_msgs in
#print_trust_assumptions i32IterAdd_eq_nat

/--
info: Trust assumptions used by i32IterAdd_eq_int:
  none
-/
#guard_msgs in
#print_trust_assumptions i32IterAdd_eq_int

/-! ## Section 2: Host-domain no-overflow bound (`ConsumerInt32NoOverflow`) and table range -/

/-- **Host-domain no-overflow bound** for D6's fixed consumer
(`kernel_consumer_m_parallel_scatter_group_gemm`, `allgather_group_gemm_fixed.py:559-599`).
Every field is a host-checkable inequality over the launch parameters `(g, BM, BN, G, N, sam, sak,
sbe, sbk, sbn, scm, scn, nbm, numExperts)`. -/
structure ConsumerInt32NoOverflow
    (g : Shape) (BM BN G N sam sak sbe sbk sbn scm scn nbm numExperts : Nat) : Prop where
  /-- `tl.cdiv(N, BLOCK_SIZE_N)` left-to-right numerator `N + BLOCK_SIZE_N < 2^31` (L561);
  also bounds `N`, `BLOCK_SIZE_N`, `num_block_n`, `pid_n * BLOCK_SIZE_N + arange` (L579, L596),
  and `(pid_n * BLOCK_SIZE_N + arange) % N` (L579). -/
  cdiv_N_lt : N + BN < 2 ^ 31
  /-- Launch grid size `npid = num_block_m * num_block_n < 2^31` (L563–564);
  bounds `pid`, `npid`, `num_block_m`, and `ntiles_pad ≤ num_block_m`. -/
  grid_lt : nbm * ((N + BN - 1) / BN) < 2 ^ 31
  /-- `swizzle_2d` group span `GROUP_SIZE_M * num_block_n < 2^31` (L522, L566);
  together with `grid_lt` bounds every intermediate of `swizzle_2d`. -/
  swizzle_group_lt : G * ((N + BN - 1) / BN) < 2 ^ 31
  /-- Padded token-index table span `num_block_m * BLOCK_SIZE_M < 2^31` (L572);
  bounds `tiled_m * BLOCK_SIZE_M + arange` for all `tiled_m < num_block_m`. -/
  token_id_lt : nbm * BM < 2 ^ 31
  /-- Output slot count `M < 2^31` (L574 `token_mask`). -/
  M_lt : g.M < 2 ^ 31
  /-- `TOP_K < 2^31` (L577 `offs_token // TOP_K`). -/
  topk_lt : g.topk < 2 ^ 31
  /-- `BLOCK_SIZE_M < 2^31` (L572). -/
  BM_lt : BM < 2 ^ 31
  /-- `numExperts < 2^31` (L580 `offs_be`). -/
  numExperts_lt : numExperts < 2 ^ 31
  /-- K-loop `tl.cdiv(K, BLOCK_SIZE_K)` left-to-right numerator `K + BLOCK_SIZE_K < 2^31`
  (L586–588); bounds `K`, `BLOCK_SIZE_K`, `kIters`, `k * BLOCK_SIZE_K`, and `K - k * BLOCK_SIZE_K`. -/
  cdiv_K_lt : g.K + g.bk < 2 ^ 31
  /-- A-operand pointer offset across all valid rows and all `cdiv(K, BLOCK_SIZE_K)` K-loop
  increments (L577, L591): `(w * rows - 1) * stride_am + (kIters * BK + BK - 1) * stride_ak < 2^31`. -/
  a_offset_lt : (g.w * g.rows - 1) * sam + (g.kIters * g.bk + g.bk - 1) * sak < 2 ^ 31
  /-- Scalar `stride_am < 2^31` (L577; also bounds `-stride_am` on `-1`-padded lanes). -/
  a_stride_m_lt : sam < 2 ^ 31
  /-- K-loop A increment `BLOCK_SIZE_K * stride_ak < 2^31` (L591). -/
  a_step_lt : g.bk * sak < 2 ^ 31
  /-- B-operand pointer offset across all experts, columns `< N`, and all `cdiv(K, BLOCK_SIZE_K)`
  K-loop increments (L583, L592):
  `(numExperts - 1) * stride_be + (kIters * BK + BK - 1) * stride_bk + (N - 1) * stride_bn < 2^31`. -/
  b_offset_lt :
    (numExperts - 1) * sbe + (g.kIters * g.bk + g.bk - 1) * sbk + (N - 1) * sbn < 2 ^ 31
  /-- Scalar `stride_be < 2^31` (L583). -/
  b_stride_e_lt : sbe < 2 ^ 31
  /-- K-loop B increment `BLOCK_SIZE_K * stride_bk < 2^31` (L592). -/
  b_step_lt : g.bk * sbk < 2 ^ 31
  /-- Scalar `stride_bn < 2^31` (L583). -/
  b_stride_n_lt : sbn < 2 ^ 31
  /-- C-operand pointer offset across all valid tokens and all column lanes `offs_cn < nbn * BN`
  (L596–597): `(M - 1) * stride_cm + (num_block_n * BN - 1) * stride_cn < 2^31`. -/
  c_offset_lt : (g.M - 1) * scm + (((N + BN - 1) / BN) * BN - 1) * scn < 2 ^ 31
  /-- Scalar `stride_cm < 2^31` (L597; also bounds `-stride_cm` on `-1`-padded lanes). -/
  c_stride_m_lt : scm < 2 ^ 31
  /-- Scalar `stride_cn < 2^31` (L597). -/
  c_stride_n_lt : scn < 2 ^ 31

/-- Complementary upper/word bounds on the routing tables beyond `RoutingTables` (which states
`ntilesPad ≤ numBlockM`, `0 ≤ tiledM pm`, and `0 ≤ expertIds pm`, but does not upper-bound
`tiledM`, `expertIds`, or masked-off `sorted_token_ids` entries). Discharged directly from
`runRoutingAndSwizzleI32` by `routing_swizzle_i32_discharges_tableRange`. -/
structure RoutingTableRange (BM ntilesPad numBlockM numExperts : Nat)
    (tiledM sortedIds expertIds : Nat → Int) : Prop where
  /-- Every running tile's `tiled_m` stays below `num_block_m`. -/
  tiled_lt : ∀ pm < ntilesPad, tiledM pm < (numBlockM : Int)
  /-- Every running tile's `expert_ids` stays below `numExperts`. -/
  expert_lt : ∀ pm < ntilesPad, expertIds pm < (numExperts : Int)
  /-- Every lane loaded from `sorted_token_ids` holds a signed 32-bit `int32` value. -/
  sorted_inInt32 : ∀ pm < ntilesPad, ∀ i < BM,
    InInt32 (sortedIds ((tiledM pm).toNat * BM + i))

/-- **Discharge lemma from `RoutingInt32Bridge.Int32NoOverflow`**: derives the five routing-shared
fields (`token_id_lt`, `M_lt`, `topk_lt`, `BM_lt`, `numExperts_lt`) directly from
`Int32NoOverflow cfg localTpSize ntilesNextPow2` without assuming them; the genuinely independent
consumer-side host bounds (`N`, `K`, `BN`, `BK`, `G`, grid/swizzle, and A/B/C strides) remain
explicit premises. -/
theorem ConsumerInt32NoOverflow.of_routingInt32NoOverflow
    {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (hrout : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (K bk : Nat) (posBk : 0 < bk)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (hcdivN : N + BN < 2 ^ 31)
    (hgrid : cfg.numBlockM * ((N + BN - 1) / BN) < 2 ^ 31)
    (hswiz : G * ((N + BN - 1) / BN) < 2 ^ 31)
    (hcdivK : K + bk < 2 ^ 31)
    (haOff : (cfg.tpSize * cfg.rows - 1) * sam + (((K + bk - 1) / bk) * bk + bk - 1) * sak < 2 ^ 31)
    (haM : sam < 2 ^ 31)
    (haStep : bk * sak < 2 ^ 31)
    (hbOff : (cfg.numExperts - 1) * sbe + (((K + bk - 1) / bk) * bk + bk - 1) * sbk + (N - 1) * sbn < 2 ^ 31)
    (hbE : sbe < 2 ^ 31)
    (hbStep : bk * sbk < 2 ^ 31)
    (hbN : sbn < 2 ^ 31)
    (hcOff : (cfg.M - 1) * scm + (((N + BN - 1) / BN) * BN - 1) * scn < 2 ^ 31)
    (hcM : scm < 2 ^ 31)
    (hcN : scn < 2 ^ 31) :
    ConsumerInt32NoOverflow (cfg.toShape K bk posBk) cfg.tileSizeM BN G N sam sak sbe sbk sbn scm
      scn cfg.numBlockM cfg.numExperts where
  cdiv_N_lt := hcdivN
  grid_lt := hgrid
  swizzle_group_lt := hswiz
  token_id_lt := hrout.padded_slots_lt
  M_lt := hrout.M_lt
  topk_lt := hrout.topk_lt
  BM_lt := hrout.tileSizeM_lt
  numExperts_lt := hrout.numExperts_lt
  cdiv_K_lt := hcdivK
  a_offset_lt := haOff
  a_stride_m_lt := haM
  a_step_lt := haStep
  b_offset_lt := hbOff
  b_stride_e_lt := hbE
  b_step_lt := hbStep
  b_stride_n_lt := hbN
  c_offset_lt := hcOff
  c_stride_m_lt := hcM
  c_stride_n_lt := hcN

/-- Discharges `RoutingTables`, `RoutingTableRange`, and the `valid ∨ padSentinel` lane property
directly from `runRoutingAndSwizzleI32` under `Int32NoOverflow`. -/
theorem routing_swizzle_i32_discharges_tableRange
    (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (rank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1)))
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hvalid : ValidTopkIds cfg topkIds)
    (hrank : rank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg topkIds ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1) schedSwiz) :
    let resI := runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
    resI.2.ntiles = (ntilesPad cfg topkIds : Int) ∧
    RoutingTables cfg.M cfg.tileSizeM resI.2.ntiles.toNat cfg.numBlockM
      resI.2.tiledM resI.1 resI.2.expertIds topkIds ∧
    RoutingTableRange cfg.tileSizeM resI.2.ntiles.toNat cfg.numBlockM cfg.numExperts
      resI.2.tiledM resI.1 resI.2.expertIds ∧
    (∀ pm < resI.2.ntiles.toNat, ∀ i < cfg.tileSizeM,
      (0 ≤ resI.1 ((resI.2.tiledM pm).toNat * cfg.tileSizeM + i) ∧
        resI.1 ((resI.2.tiledM pm).toNat * cfg.tileSizeM + i) < (cfg.M : Int)) ∨
      resI.1 ((resI.2.tiledM pm).toNat * cfg.tileSizeM + i) = -1) := by
  dsimp only
  obtain ⟨hntI, -, hrt⟩ :=
    routing_swizzle_i32_discharges_routingTables cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter schedSwiz hno hvalid hrank hposL hdvd hpow2 hHist
      hScatter hSwiz
  obtain ⟨hsorted_eq, hexp_eq, htiled_eq, -, -, -⟩ :=
    runRoutingAndSwizzleI32_eq cfg topkIds staleSorted staleSwiz rank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwiz hno hvalid hrank hposL hdvd hpow2 hHist hScatter hSwiz
  obtain ⟨hcnt, -, hsg⟩ :=
    calcSortedGatherIndex_order_independent cfg topkIds staleSorted schedHist schedScatter hvalid
      hHist hScatter
  have hhist_eq : (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1 =
      countBucket cfg topkIds := funext fun r => funext fun e => hcnt r e
  have htoNat : (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.ntiles.toNat =
      ntilesPad cfg topkIds := by
    rw [hntI, Int.toNat_natCast]
  have hswiz_props :
      let resN := runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz rank localTpSize
        ntilesNextPow2 schedHist schedScatter schedSwiz
      SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds) resN.2.tiledM resN.2.expertIds := by
    clear hntI hrt hsorted_eq hexp_eq htiled_eq htoNat hsg hcnt hno
    unfold runRoutingAndSwizzle
    dsimp only
    generalize h1 : (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1 = hist at *
    subst hhist_eq
    exact (threadblockSwizzle_discharges_swizzlePerm cfg topkIds rank localTpSize ntilesNextPow2
      staleSwiz schedSwiz hvalid hrank hposL hdvd hpow2 hSwiz).2.2.1
  obtain ⟨perm, htiled_perm, hexp_perm⟩ := hswiz_props
  have htiled_val : ∀ pm (hpm : pm < ntilesPad cfg topkIds),
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.tiledM pm =
          ((perm ⟨pm, hpm⟩).val : Int) := by
    intro pm hpm
    rw [htiled_eq]
    exact htiled_perm pm hpm
  have hexp_val : ∀ pm (hpm : pm < ntilesPad cfg topkIds),
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.expertIds pm =
          ((preExpertOfTile cfg topkIds (perm ⟨pm, hpm⟩).val : Nat) : Int) := by
    intro pm hpm
    rw [hexp_eq]
    exact hexp_perm pm hpm
  have hlane_vp : ∀ pm < ntilesPad cfg topkIds, ∀ i < cfg.tileSizeM,
      (0 ≤ (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
          ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).1
          (((runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
            ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.tiledM pm).toNat *
            cfg.tileSizeM + i) ∧
        (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
          ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).1
          (((runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
            ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.tiledM pm).toNat *
            cfg.tileSizeM + i) < (cfg.M : Int)) ∨
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
          ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).1
          (((runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
            ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.tiledM pm).toNat *
            cfg.tileSizeM + i) = -1 := by
    intro pm hpm i hi
    rw [htiled_val pm hpm, Int.toNat_natCast, hsorted_eq]
    rcases hsg.lane_valid_or_pad (perm ⟨pm, hpm⟩).val (perm ⟨pm, hpm⟩).isLt i hi with
        ⟨t, ht, hval, -⟩ | hpad
    · left
      change 0 ≤ (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).2.2 _ ∧
        (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).2.2 _ < _
      rw [hval]
      exact ⟨Int.natCast_nonneg t, Int.ofNat_lt.mpr ht⟩
    · right
      change (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).2.2 _ = -1
      rw [hpad, padSentinel_eq_negOne]
  refine ⟨hntI, hrt, ⟨?_, ?_, ?_⟩, ?_⟩
  · intro pm hpm
    rw [htoNat] at hpm
    rw [htiled_val pm hpm]
    exact Int.ofNat_lt.mpr (lt_of_lt_of_le (perm ⟨pm, hpm⟩).isLt (ntilesPad_le_numBlockM cfg topkIds hvalid))
  · intro pm hpm
    rw [htoNat] at hpm
    rw [hexp_val pm hpm]
    exact Int.ofNat_lt.mpr (hsg.expert_lt (perm ⟨pm, hpm⟩).val (perm ⟨pm, hpm⟩).isLt)
  · intro pm hpm i hi
    rw [htoNat] at hpm
    rcases hlane_vp pm hpm i hi with ⟨h0, hlt⟩ | hneg
    · have hM := hno.M_lt
      unfold InInt32 i32Min i32Max
      omega
    · rw [hneg]
      unfold InInt32 i32Min i32Max
      omega
  · intro pm hpm i hi
    rw [htoNat] at hpm
    exact hlane_vp pm hpm i hi

#axiomsClean ConsumerInt32NoOverflow.of_routingInt32NoOverflow
#axiomsClean routing_swizzle_i32_discharges_tableRange

/--
info: Trust assumptions used by ConsumerInt32NoOverflow.of_routingInt32NoOverflow:
  none
-/
#guard_msgs in
#print_trust_assumptions ConsumerInt32NoOverflow.of_routingInt32NoOverflow

/--
info: Trust assumptions used by routing_swizzle_i32_discharges_tableRange:
  none
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_i32_discharges_tableRange

/-! ## Section 3: Explicit `int32` consumer model & exact agreement -/

/-- Every signed 32-bit two's-complement intermediate of `swizzle_2d` (L521–528, inlined at L566). -/
structure Swizzle2dTraceI32 where
  numPidInGroup : Int
  groupId : Int
  firstPidM : Int
  remM : Int
  groupSizeM : Int
  pidModGroup : Int
  pidM : Int
  pidModSpan : Int
  pidN : Int

/-- Explicit `int32` model of `swizzle_2d(tile_id, num_pid_m, num_pid_n, GROUP_SIZE_M)` (L521–528). -/
def swizzle2dTraceI32 (tileId numPidM numPidN groupSizeM : Int) : Swizzle2dTraceI32 :=
  let numPidInGroup := i32Mul groupSizeM numPidN
  let groupId := i32Div tileId numPidInGroup
  let firstPidM := i32Mul groupId groupSizeM
  let remM := i32Sub numPidM firstPidM
  let groupSizeM' := min remM groupSizeM
  let pidModGroup := i32Mod tileId groupSizeM'
  let pidM := i32Add firstPidM pidModGroup
  let pidModSpan := i32Mod tileId numPidInGroup
  let pidN := i32Div pidModSpan groupSizeM'
  { numPidInGroup := numPidInGroup
    groupId := groupId
    firstPidM := firstPidM
    remM := remM
    groupSizeM := groupSizeM'
    pidModGroup := pidModGroup
    pidM := pidM
    pidModSpan := pidModSpan
    pidN := pidN }

/-- Under `nbm * nbn < 2^31` and `G * nbn < 2^31`, every intermediate of `swizzle2dTraceI32` lies
in `[-2^31, 2^31 - 1]` and matches the unbounded `Nat`/`Int` value (`Consumer.swizzle`). -/
theorem swizzle2dTraceI32_exact (nbm nbn G pid : Nat)
    (hnbn : 0 < nbn) (hG : 0 < G) (hlt : pid < nbm * nbn)
    (hgrid : nbm * nbn < 2 ^ 31) (hswiz : G * nbn < 2 ^ 31) :
    let tr := swizzle2dTraceI32 (pid : Int) (nbm : Int) (nbn : Int) (G : Int)
    let span := G * nbn
    let grp := pid / span
    let first := grp * G
    let size := min (nbm - first) G
    (InInt32 tr.numPidInGroup ∧ tr.numPidInGroup = (span : Int)) ∧
    (InInt32 tr.groupId ∧ tr.groupId = (grp : Int)) ∧
    (InInt32 tr.firstPidM ∧ tr.firstPidM = (first : Int)) ∧
    (InInt32 tr.remM ∧ tr.remM = ((nbm - first : Nat) : Int)) ∧
    (InInt32 tr.groupSizeM ∧ tr.groupSizeM = (size : Int)) ∧
    (InInt32 tr.pidModGroup ∧ tr.pidModGroup = ((pid % size : Nat) : Int)) ∧
    (InInt32 tr.pidM ∧ tr.pidM = ((swizzle nbm nbn G pid).1 : Int)) ∧
    (InInt32 tr.pidModSpan ∧ tr.pidModSpan = ((pid % span : Nat) : Int)) ∧
    (InInt32 tr.pidN ∧ tr.pidN = ((swizzle nbm nbn G pid).2 : Int)) := by
  dsimp only
  have hnbm_lt : nbm < 2 ^ 31 :=
    lt_of_le_of_lt (by simpa [Nat.mul_one] using Nat.mul_le_mul_left nbm hnbn) hgrid
  have hpid_lt : pid < 2 ^ 31 := lt_trans hlt hgrid
  obtain ⟨hfirst_lt, hsize_pos, hsize_le_G, hfirst_add_size, hrem_lt⟩ :=
    T07.Grouped.bounds (rows := nbm) hnbn hG hlt
  dsimp only [T07.Grouped.firstRow, T07.Grouped.height] at hfirst_lt hsize_pos hsize_le_G hfirst_add_size hrem_lt
  set span := G * nbn
  set grp := pid / span
  set first := grp * G
  set size := min (nbm - first) G
  have hspan_pos : 0 < span := Nat.mul_pos hG hnbn
  have hgrp_lt : grp < 2 ^ 31 := lt_of_le_of_lt (Nat.div_le_self pid span) hpid_lt
  have hfirst_lt31 : first < 2 ^ 31 := lt_trans hfirst_lt hnbm_lt
  have hremM_lt31 : nbm - first < 2 ^ 31 := lt_of_le_of_lt (Nat.sub_le nbm first) hnbm_lt
  have hG_lt : G < 2 ^ 31 :=
    lt_of_le_of_lt (by simpa [Nat.mul_one] using Nat.mul_le_mul_left G hnbn) hswiz
  have hsize_lt31 : size < 2 ^ 31 := lt_of_le_of_lt hsize_le_G hG_lt
  have hmodG_lt : pid % size < size := Nat.mod_lt pid hsize_pos
  have hmodG_lt31 : pid % size < 2 ^ 31 := lt_trans hmodG_lt hsize_lt31
  have hpidM_lt : first + pid % size < nbm := by omega
  have hpidM_lt31 : first + pid % size < 2 ^ 31 := lt_trans hpidM_lt hnbm_lt
  have hmodS_lt : pid % span < span := Nat.mod_lt pid hspan_pos
  have hmodS_lt31 : pid % span < 2 ^ 31 := lt_trans hmodS_lt hswiz
  have hpidN_lt : pid % span / size < nbn :=
    (Nat.div_lt_iff_lt_mul hsize_pos).mpr (by simpa [Nat.mul_comm] using hrem_lt)
  have hnbn_lt : nbn < 2 ^ 31 :=
    lt_of_le_of_lt (by simpa [Nat.one_mul] using Nat.mul_le_mul_right nbn hG) hswiz
  have hpidN_lt31 : pid % span / size < 2 ^ 31 := lt_trans hpidN_lt hnbn_lt
  have h1 : i32Mul (G : Int) (nbn : Int) = (span : Int) := by
    rw [i32Mul_eq]
    · exact_mod_cast rfl
    · have : (G : Int) * (nbn : Int) = (span : Int) := by exact_mod_cast rfl
      rw [this]; exact inInt32_ofNat hswiz
  have h2 : i32Div (pid : Int) (span : Int) = (grp : Int) := i32Div_ofNat hpid_lt
  have h3 : i32Mul (grp : Int) (G : Int) = (first : Int) := by
    rw [i32Mul_eq]
    · exact_mod_cast rfl
    · have : (grp : Int) * (G : Int) = (first : Int) := by exact_mod_cast rfl
      rw [this]; exact inInt32_ofNat hfirst_lt31
  have h4 : i32Sub (nbm : Int) (first : Int) = ((nbm - first : Nat) : Int) := by
    have hsub : (nbm : Int) - (first : Int) = ((nbm - first : Nat) : Int) :=
      (Int.ofNat_sub (Nat.le_of_lt hfirst_lt)).symm
    rw [i32Sub_eq]
    · exact hsub
    · rw [hsub]; exact inInt32_ofNat hremM_lt31
  have h5 : min ((nbm - first : Nat) : Int) (G : Int) = (size : Int) := by
    exact_mod_cast rfl
  have h6 : i32Mod (pid : Int) (size : Int) = ((pid % size : Nat) : Int) := i32Mod_ofNat hpid_lt
  have h7 : i32Add (first : Int) ((pid % size : Nat) : Int) = ((first + pid % size : Nat) : Int) := by
    rw [i32Add_eq]
    · exact_mod_cast rfl
    · have : (first : Int) + ((pid % size : Nat) : Int) = ((first + pid % size : Nat) : Int) := by
        exact_mod_cast rfl
      rw [this]; exact inInt32_ofNat hpidM_lt31
  have h8 : i32Mod (pid : Int) (span : Int) = ((pid % span : Nat) : Int) := i32Mod_ofNat hpid_lt
  have h9 : i32Div ((pid % span : Nat) : Int) (size : Int) = ((pid % span / size : Nat) : Int) :=
    i32Div_ofNat hmodS_lt31
  unfold swizzle2dTraceI32 swizzle
  dsimp only
  rw [h1, h2, h3, h4, h5, h6, h7, h8, h9]
  exact ⟨⟨inInt32_ofNat hswiz, rfl⟩,
    ⟨inInt32_ofNat hgrp_lt, rfl⟩,
    ⟨inInt32_ofNat hfirst_lt31, rfl⟩,
    ⟨inInt32_ofNat hremM_lt31, rfl⟩,
    ⟨inInt32_ofNat hsize_lt31, rfl⟩,
    ⟨inInt32_ofNat hmodG_lt31, rfl⟩,
    ⟨inInt32_ofNat hpidM_lt31, rfl⟩,
    ⟨inInt32_ofNat hmodS_lt31, rfl⟩,
    ⟨inInt32_ofNat hpidN_lt31, rfl⟩⟩

#axiomsClean swizzle2dTraceI32_exact

/--
info: Trust assumptions used by swizzle2dTraceI32_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions swizzle2dTraceI32_exact

/-- Complete signed 32-bit two's-complement trace of every index and pointer-offset expression in
D6's fixed consumer (`allgather_group_gemm_fixed.py:559-599`) for one CTA `pid`, lane `(i, j, jk)`,
and K-loop step `iter`. -/
structure ConsumerIndicesI32 where
  -- Top code (L559–569)
  pidI32 : Int
  ntilesPadI32 : Int
  numBlockNI32 : Int
  npidI32 : Int
  numBlockMI32 : Int
  swiz : Swizzle2dTraceI32
  pidMI32 : Int
  pidNI32 : Int
  runsTile : Bool
  -- Pre-barrier code (L571–580)
  tiledMI32 : Int
  tiledMBaseI32 : Int
  offsTokenIdI32 : Int
  offsTokenI32 : Int
  tokenMaskI32 : Bool
  offsKI32 : Int
  aRowI32 : Int
  aRowOffI32 : Int
  aKOffI32 : Int
  aPtrInitOffI32 : Int
  pidNBaseI32 : Int
  offsCnPreI32 : Int
  offsBnI32 : Int
  offsBeI32 : Int
  -- Post-barrier code (L583–598)
  bExpOffI32 : Int
  bKOffI32 : Int
  bExpKOffI32 : Int
  bColOffI32 : Int
  bPtrInitOffI32 : Int
  kItersI32 : Int
  kIterScaledI32 : Int
  kRestI32 : Int
  aStepI32 : Int
  bStepI32 : Int
  aPtrIterOffI32 : Int
  bPtrIterOffI32 : Int
  offsCnI32 : Int
  cRowOffI32 : Int
  cColOffI32 : Int
  cPtrOffI32 : Int
  cMaskI32 : Bool

/-- Functional signed 32-bit two's-complement model of all index and pointer-offset arithmetic in
the fixed consumer (`allgather_group_gemm_fixed.py:559-599`). -/
def consumerIndicesI32 (g : Shape) (BM BN G N sam sak sbe sbk sbn scm scn nbm : Nat)
    (ntp : Int) (tiledM sortedIds expertIds : Nat → Int)
    (pid : Nat) (i : Fin BM) (j : Fin BN) (jk : Fin g.bk) (iter : Nat) : ConsumerIndicesI32 :=
  -- Top code (L559–569)
  let pidI32 := wrapI32 (pid : Int)
  let ntilesPadI32 := wrapI32 ntp
  let numBlockNI32 := i32Cdiv (wrapI32 (N : Int)) (wrapI32 (BN : Int))
  let npidI32 := wrapI32 ((nbm * ((N + BN - 1) / BN) : Nat) : Int)
  let numBlockMI32 := i32Div npidI32 numBlockNI32
  let swiz := swizzle2dTraceI32 pidI32 numBlockMI32 numBlockNI32 (wrapI32 (G : Int))
  let pidMI32 := swiz.pidM
  let pidNI32 := swiz.pidN
  let runsTile := decide (pidMI32 < ntilesPadI32)
  -- Pre-barrier code (L571–580)
  let tiledMI32 := wrapI32 (tiledM pidMI32.toNat)
  let tiledMBaseI32 := i32Mul tiledMI32 (wrapI32 (BM : Int))
  let offsTokenIdI32 := i32Add tiledMBaseI32 (wrapI32 (i.val : Int))
  let offsTokenI32 := wrapI32 (sortedIds offsTokenIdI32.toNat)
  let tokenMaskI32 := decide (offsTokenI32 < wrapI32 (g.M : Int)) && decide (offsTokenI32 ≥ 0)
  let offsKI32 := wrapI32 (jk.val : Int)
  let aRowI32 := i32Div offsTokenI32 (wrapI32 (g.topk : Int))
  let aRowOffI32 := i32Mul aRowI32 (wrapI32 (sam : Int))
  let aKOffI32 := i32Mul offsKI32 (wrapI32 (sak : Int))
  let aPtrInitOffI32 := i32Add aRowOffI32 aKOffI32
  let pidNBaseI32 := i32Mul pidNI32 (wrapI32 (BN : Int))
  let offsCnPreI32 := i32Add pidNBaseI32 (wrapI32 (j.val : Int))
  let offsBnI32 := i32Mod offsCnPreI32 (wrapI32 (N : Int))
  let offsBeI32 := wrapI32 (expertIds pidMI32.toNat)
  -- Post-barrier code (L583–598)
  let bExpOffI32 := i32Mul offsBeI32 (wrapI32 (sbe : Int))
  let bKOffI32 := i32Mul offsKI32 (wrapI32 (sbk : Int))
  let bExpKOffI32 := i32Add bExpOffI32 bKOffI32
  let bColOffI32 := i32Mul offsBnI32 (wrapI32 (sbn : Int))
  let bPtrInitOffI32 := i32Add bExpKOffI32 bColOffI32
  let kItersI32 := i32Cdiv (wrapI32 (g.K : Int)) (wrapI32 (g.bk : Int))
  let kIterScaledI32 := i32Mul (wrapI32 (iter : Int)) (wrapI32 (g.bk : Int))
  let kRestI32 := i32Sub (wrapI32 (g.K : Int)) kIterScaledI32
  let aStepI32 := i32Mul (wrapI32 (g.bk : Int)) (wrapI32 (sak : Int))
  let bStepI32 := i32Mul (wrapI32 (g.bk : Int)) (wrapI32 (sbk : Int))
  let aPtrIterOffI32 := i32IterAdd aPtrInitOffI32 aStepI32 iter
  let bPtrIterOffI32 := i32IterAdd bPtrInitOffI32 bStepI32 iter
  let offsCnI32 := i32Add (i32Mul pidNI32 (wrapI32 (BN : Int))) (wrapI32 (j.val : Int))
  let cRowOffI32 := i32Mul offsTokenI32 (wrapI32 (scm : Int))
  let cColOffI32 := i32Mul offsCnI32 (wrapI32 (scn : Int))
  let cPtrOffI32 := i32Add cRowOffI32 cColOffI32
  let cMaskI32 := tokenMaskI32 && decide (offsCnI32 < wrapI32 (N : Int))
  { pidI32, ntilesPadI32, numBlockNI32, npidI32, numBlockMI32, swiz, pidMI32, pidNI32, runsTile,
    tiledMI32, tiledMBaseI32, offsTokenIdI32, offsTokenI32, tokenMaskI32, offsKI32,
    aRowI32, aRowOffI32, aKOffI32, aPtrInitOffI32, pidNBaseI32, offsCnPreI32, offsBnI32, offsBeI32,
    bExpOffI32, bKOffI32, bExpKOffI32, bColOffI32, bPtrInitOffI32,
    kItersI32, kIterScaledI32, kRestI32, aStepI32, bStepI32, aPtrIterOffI32, bPtrIterOffI32,
    offsCnI32, cRowOffI32, cColOffI32, cPtrOffI32, cMaskI32 }

/-- **Main exact-agreement theorem (`consumerIndices_int32_exact`)**:
under `ConsumerInt32NoOverflow`, `HostLaunch`, `RoutingTables`, and `RoutingTableRange`, for every
program `pid < num_block_m * cdiv(N, BLOCK_SIZE_N)`, every lane `(i, j, jk)`, and every K-loop step
`iter ≤ cdiv(K, BLOCK_SIZE_K)`, every intermediate `int32` value in `consumerIndicesI32` lies in
`[-2^31, 2^31 - 1]` and equals the exact unbounded `Int` value computed by the lowered fixed
consumer (`topStmts`, `preStmts`, `postStmts`), including valid token lanes (`0 ≤ offs_token < M`)
and `0xffffffff` (`-1`) padded lanes. -/
theorem consumerIndices_int32_exact
    (g : Shape) (BM BN G N sam sak sbe sbk sbn scm scn nbm ntp numExperts : Nat)
    (tiledM sortedIds expertIds : Nat → Int) (expertOf : Nat → Nat)
    (hno : ConsumerInt32NoOverflow g BM BN G N sam sak sbe sbk sbn scm scn nbm numExperts)
    (host : HostLaunch g BN G N scm scn)
    (hroute : RoutingTables g.M BM ntp nbm tiledM sortedIds expertIds expertOf)
    (hrange : RoutingTableRange BM ntp nbm numExperts tiledM sortedIds expertIds)
    (pid : Nat) (hlt : pid < nbm * ((N + BN - 1) / BN))
    (i : Fin BM) (j : Fin BN) (jk : Fin g.bk) (iter : Nat) (hiter : iter ≤ g.kIters) :
    let nbn := (N + BN - 1) / BN
    let pm := (swizzle nbm nbn G pid).1
    let pn := (swizzle nbm nbn G pid).2
    let out := consumerIndicesI32 g BM BN G N sam sak sbe sbk sbn scm scn nbm (ntp : Int)
      tiledM sortedIds expertIds pid i j jk iter
    -- 1. Top code (L559–569): every intermediate fits in int32 and matches unbounded Int.
    ((InInt32 out.pidI32 ∧ out.pidI32 = (pid : Int)) ∧
     (InInt32 out.ntilesPadI32 ∧ out.ntilesPadI32 = (ntp : Int)) ∧
     (InInt32 out.numBlockNI32 ∧ out.numBlockNI32 = (nbn : Int)) ∧
     (InInt32 out.npidI32 ∧ out.npidI32 = ((nbm * nbn : Nat) : Int)) ∧
     (InInt32 out.numBlockMI32 ∧ out.numBlockMI32 = (nbm : Int)) ∧
     (InInt32 out.swiz.numPidInGroup ∧ out.swiz.numPidInGroup = ((G * nbn : Nat) : Int)) ∧
     (InInt32 out.swiz.groupId ∧ out.swiz.groupId = ((pid / (G * nbn) : Nat) : Int)) ∧
     (InInt32 out.swiz.firstPidM ∧ out.swiz.firstPidM = ((pid / (G * nbn) * G : Nat) : Int)) ∧
     (InInt32 out.swiz.remM ∧ out.swiz.remM = ((nbm - pid / (G * nbn) * G : Nat) : Int)) ∧
     (InInt32 out.swiz.groupSizeM ∧
       out.swiz.groupSizeM = ((min (nbm - pid / (G * nbn) * G) G : Nat) : Int)) ∧
     (InInt32 out.swiz.pidModGroup ∧
       out.swiz.pidModGroup = ((pid % min (nbm - pid / (G * nbn) * G) G : Nat) : Int)) ∧
     (InInt32 out.pidMI32 ∧ out.pidMI32 = (pm : Int)) ∧
     (InInt32 out.swiz.pidModSpan ∧ out.swiz.pidModSpan = ((pid % (G * nbn) : Nat) : Int)) ∧
     (InInt32 out.pidNI32 ∧ out.pidNI32 = (pn : Int)) ∧
     out.runsTile = decide (pm < ntp)) ∧
    -- 2. Active CTA (`pm < ntp`): pre-barrier, B-offset, K-loop, offs_cn, and A/C offsets.
    (pm < ntp →
      let tm := (tiledM pm).toNat
      let tok := sortedIds (tm * BM + i.val)
      let e := (expertIds pm).toNat
      let cn := pn * BN + j.val
      let bn := cn % N
      -- 2a. Unconditional pre-barrier & post-barrier indices (all lanes)
      ((InInt32 out.tiledMI32 ∧ out.tiledMI32 = tiledM pm) ∧
       (InInt32 out.tiledMBaseI32 ∧ out.tiledMBaseI32 = ((tm * BM : Nat) : Int)) ∧
       (InInt32 out.offsTokenIdI32 ∧ out.offsTokenIdI32 = ((tm * BM + i.val : Nat) : Int)) ∧
       (InInt32 out.offsTokenI32 ∧ out.offsTokenI32 = tok) ∧
       out.tokenMaskI32 = (decide (tok < (g.M : Int)) && decide (tok ≥ 0)) ∧
       (InInt32 out.offsKI32 ∧ out.offsKI32 = (jk.val : Int)) ∧
       (InInt32 out.aKOffI32 ∧ out.aKOffI32 = ((jk.val * sak : Nat) : Int)) ∧
       (InInt32 out.pidNBaseI32 ∧ out.pidNBaseI32 = ((pn * BN : Nat) : Int)) ∧
       (InInt32 out.offsCnPreI32 ∧ out.offsCnPreI32 = (cn : Int)) ∧
       (InInt32 out.offsBnI32 ∧ out.offsBnI32 = (bn : Int)) ∧
       (InInt32 out.offsBeI32 ∧ out.offsBeI32 = expertIds pm) ∧
       (InInt32 out.bExpOffI32 ∧ out.bExpOffI32 = ((e * sbe : Nat) : Int)) ∧
       (InInt32 out.bKOffI32 ∧ out.bKOffI32 = ((jk.val * sbk : Nat) : Int)) ∧
       (InInt32 out.bExpKOffI32 ∧ out.bExpKOffI32 = ((e * sbe + jk.val * sbk : Nat) : Int)) ∧
       (InInt32 out.bColOffI32 ∧ out.bColOffI32 = ((bn * sbn : Nat) : Int)) ∧
       (InInt32 out.bPtrInitOffI32 ∧
         out.bPtrInitOffI32 = ((e * sbe + jk.val * sbk + bn * sbn : Nat) : Int)) ∧
       (InInt32 out.kItersI32 ∧ out.kItersI32 = (g.kIters : Int)) ∧
       (InInt32 out.aStepI32 ∧ out.aStepI32 = ((g.bk * sak : Nat) : Int)) ∧
       (InInt32 out.bStepI32 ∧ out.bStepI32 = ((g.bk * sbk : Nat) : Int)) ∧
       (InInt32 out.bPtrIterOffI32 ∧
         out.bPtrIterOffI32 = ((e * sbe + (iter * g.bk + jk.val) * sbk + bn * sbn : Nat) : Int)) ∧
       (InInt32 out.offsCnI32 ∧ out.offsCnI32 = (cn : Int)) ∧
       (InInt32 out.cColOffI32 ∧ out.cColOffI32 = ((cn * scn : Nat) : Int)) ∧
       out.cMaskI32 = (decide (tok < (g.M : Int)) && decide (tok ≥ 0) && decide (cn < N))) ∧
      -- 2b. K-loop mask expression `K - k * BLOCK_SIZE_K` for every active iteration `iter < kIters`
      (iter < g.kIters →
        (InInt32 out.kIterScaledI32 ∧ out.kIterScaledI32 = ((iter * g.bk : Nat) : Int)) ∧
        (InInt32 out.kRestI32 ∧ out.kRestI32 = (g.K : Int) - ((iter * g.bk : Nat) : Int))) ∧
      -- 2c. Valid token lane (`0 ≤ tok < g.M`, i.e., `token_mask = true`): exact A and C offsets
      (∀ t : Nat, tok = (t : Int) → t < g.M →
        (InInt32 out.aRowI32 ∧ out.aRowI32 = ((t / g.topk : Nat) : Int)) ∧
        (InInt32 out.aRowOffI32 ∧ out.aRowOffI32 = ((t / g.topk * sam : Nat) : Int)) ∧
        (InInt32 out.aPtrInitOffI32 ∧
          out.aPtrInitOffI32 = ((t / g.topk * sam + jk.val * sak : Nat) : Int)) ∧
        (InInt32 out.aPtrIterOffI32 ∧
          out.aPtrIterOffI32 = ((t / g.topk * sam + (iter * g.bk + jk.val) * sak : Nat) : Int)) ∧
        (InInt32 out.cRowOffI32 ∧ out.cRowOffI32 = ((t * scm : Nat) : Int)) ∧
        (InInt32 out.cPtrOffI32 ∧ out.cPtrOffI32 = ((t * scm + cn * scn : Nat) : Int))) ∧
      -- 2d. Padded sentinel lane (`tok = -1`, `0xffffffff`): exact A and C offsets in int32
      (tok = -1 →
        (InInt32 out.aRowI32 ∧ out.aRowI32 = Int.tdiv (-1 : Int) (g.topk : Int)) ∧
        (InInt32 out.aRowOffI32 ∧ out.aRowOffI32 = Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int)) ∧
        (InInt32 out.aPtrInitOffI32 ∧
          out.aPtrInitOffI32 =
            Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) + ((jk.val * sak : Nat) : Int)) ∧
        (InInt32 out.aPtrIterOffI32 ∧
          out.aPtrIterOffI32 =
            Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) +
              (((iter * g.bk + jk.val) * sak : Nat) : Int)) ∧
        (InInt32 out.cRowOffI32 ∧ out.cRowOffI32 = -(scm : Int)) ∧
        (InInt32 out.cPtrOffI32 ∧ out.cPtrOffI32 = -(scm : Int) + ((cn * scn : Nat) : Int)))) := by
  dsimp only
  set nbn := (N + BN - 1) / BN with hnbn_def
  set pm := (swizzle nbm nbn G pid).1 with hpm_def
  set pn := (swizzle nbm nbn G pid).2 with hpn_def
  have hnbn_pos : 0 < nbn := Nat.div_pos (by have := host.posN; have := host.posBN; omega) host.posBN
  have hN_lt : N < 2 ^ 31 := by have := hno.cdiv_N_lt; omega
  have hBN_lt : BN < 2 ^ 31 := by have := hno.cdiv_N_lt; omega
  have hG_lt : G < 2 ^ 31 :=
    lt_of_le_of_lt (by simpa [Nat.mul_one] using Nat.mul_le_mul_left G hnbn_pos) hno.swizzle_group_lt
  have hnbn_lt : nbn < 2 ^ 31 :=
    lt_of_le_of_lt (by simpa [Nat.one_mul] using Nat.mul_le_mul_right nbn host.posG) hno.swizzle_group_lt
  have hnbm_lt : nbm < 2 ^ 31 :=
    lt_of_le_of_lt (by simpa [Nat.mul_one] using Nat.mul_le_mul_left nbm hnbn_pos) hno.grid_lt
  have hntp_lt : ntp < 2 ^ 31 := lt_of_le_of_lt hroute.pad_le hnbm_lt
  have hpid_lt : pid < 2 ^ 31 := lt_trans hlt hno.grid_lt
  have hK_lt : g.K < 2 ^ 31 := by have := hno.cdiv_K_lt; omega
  have hBK_lt : g.bk < 2 ^ 31 := by have := hno.cdiv_K_lt; omega
  have hsak_lt : sak < 2 ^ 31 :=
    lt_of_le_of_lt (by simpa [Nat.one_mul] using Nat.mul_le_mul_right sak g.posBk) hno.a_step_lt
  have hsbk_lt : sbk < 2 ^ 31 :=
    lt_of_le_of_lt (by simpa [Nat.one_mul] using Nat.mul_le_mul_right sbk g.posBk) hno.b_step_lt
  -- Top-code scalar equalities
  have hpidI : wrapI32 (pid : Int) = (pid : Int) := wrapI32_ofNat hpid_lt
  have hntpI : wrapI32 (ntp : Int) = (ntp : Int) := wrapI32_ofNat hntp_lt
  have hnbnI : i32Cdiv (wrapI32 (N : Int)) (wrapI32 (BN : Int)) = (nbn : Int) := by
    rw [wrapI32_ofNat hN_lt, wrapI32_ofNat hBN_lt, i32Cdiv_ofNat host.posBN hno.cdiv_N_lt]
    rfl
  have hnpidI : wrapI32 ((nbm * nbn : Nat) : Int) = ((nbm * nbn : Nat) : Int) :=
    wrapI32_ofNat hno.grid_lt
  have hnbmI : i32Div ((nbm * nbn : Nat) : Int) (nbn : Int) = (nbm : Int) := by
    rw [i32Div_ofNat hno.grid_lt, Nat.mul_div_cancel nbm hnbn_pos]
  have hswiz_ex := swizzle2dTraceI32_exact nbm nbn G pid hnbn_pos host.posG hlt hno.grid_lt
    hno.swizzle_group_lt
  have hswiz_eq : swizzle2dTraceI32 (wrapI32 (pid : Int))
      (i32Div (wrapI32 ((nbm * nbn : Nat) : Int)) (i32Cdiv (wrapI32 (N : Int)) (wrapI32 (BN : Int))))
      (i32Cdiv (wrapI32 (N : Int)) (wrapI32 (BN : Int))) (wrapI32 (G : Int)) =
      swizzle2dTraceI32 (pid : Int) (nbm : Int) (nbn : Int) (G : Int) := by
    rw [hpidI, hnbnI, hnpidI, hnbmI, wrapI32_ofNat hG_lt]
  -- Bounds on `pm` and `pn`
  obtain ⟨perm, hperm⟩ := swizzle_perm (nbm := nbm) hnbn_pos host.posG
  have hpm_lt_nbm : pm < nbm := by
    have hp := congrArg Prod.fst (hperm ⟨pid, hlt⟩)
    rw [← hpm_def] at hp
    rw [← hp]; exact (perm ⟨pid, hlt⟩).1.isLt
  have hpn_lt_nbn : pn < nbn := by
    have hp := congrArg Prod.snd (hperm ⟨pid, hlt⟩)
    rw [← hpn_def] at hp
    rw [← hp]; exact (perm ⟨pid, hlt⟩).2.isLt
  have hpm_eq_swiz : (swizzle2dTraceI32 (pid : Int) (nbm : Int) (nbn : Int) (G : Int)).pidM = (pm : Int) :=
    hswiz_ex.2.2.2.2.2.2.1.2
  have hpn_eq_swiz : (swizzle2dTraceI32 (pid : Int) (nbm : Int) (nbn : Int) (G : Int)).pidN = (pn : Int) :=
    hswiz_ex.2.2.2.2.2.2.2.2.2
  constructor
  · -- Part 1: Top code
    unfold consumerIndicesI32
    dsimp only
    rw [hswiz_eq, hpidI, hntpI, hnbnI, hnpidI, hnbmI]
    refine ⟨⟨inInt32_ofNat hpid_lt, rfl⟩,
      ⟨inInt32_ofNat hntp_lt, rfl⟩,
      ⟨inInt32_ofNat hnbn_lt, rfl⟩,
      ⟨inInt32_ofNat hno.grid_lt, rfl⟩,
      ⟨inInt32_ofNat hnbm_lt, rfl⟩,
      hswiz_ex.1, hswiz_ex.2.1, hswiz_ex.2.2.1, hswiz_ex.2.2.2.1, hswiz_ex.2.2.2.2.1,
      hswiz_ex.2.2.2.2.2.1, hswiz_ex.2.2.2.2.2.2.1, hswiz_ex.2.2.2.2.2.2.2.1,
      hswiz_ex.2.2.2.2.2.2.2.2, ?_⟩
    rw [hpm_eq_swiz]
    simp only [Nat.cast_lt]
  · -- Part 2: Active CTA (`pm < ntp`)
    intro hpm_ntp
    set tm := (tiledM pm).toNat with htm_def
    set tok := sortedIds (tm * BM + i.val) with htok_def
    set e := (expertIds pm).toNat with he_def
    set cn := pn * BN + j.val with hcn_def
    set bn := cn % N with hbn_def
    have htm_nonneg : 0 ≤ tiledM pm := hroute.tiled_nonneg pm hpm_ntp
    have htm_cast : (tm : Int) = tiledM pm := Int.toNat_of_nonneg htm_nonneg
    have htm_lt_nbm : tm < nbm := by
      have hlt' := hrange.tiled_lt pm hpm_ntp
      rw [← htm_cast] at hlt'
      exact Int.ofNat_lt.mp hlt'
    have htm_lt31 : tm < 2 ^ 31 := lt_trans htm_lt_nbm hnbm_lt
    have htmBM_lt : tm * BM + i.val < nbm * BM := by
      have hmul : (tm + 1) * BM ≤ nbm * BM := Nat.mul_le_mul_right BM htm_lt_nbm
      rw [Nat.add_mul, Nat.one_mul] at hmul
      exact lt_of_lt_of_le (Nat.add_lt_add_left i.isLt (tm * BM)) hmul
    have htmBM_lt31 : tm * BM + i.val < 2 ^ 31 := lt_trans htmBM_lt hno.token_id_lt
    have htmBase_lt31 : tm * BM < 2 ^ 31 := lt_of_le_of_lt (Nat.le_add_right _ _) htmBM_lt31
    have htok_in : InInt32 tok := hrange.sorted_inInt32 pm hpm_ntp i.val i.isLt
    have hjk_lt31 : jk.val < 2 ^ 31 := lt_trans jk.isLt hBK_lt
    have he_nonneg : 0 ≤ expertIds pm := hroute.expert_nonneg pm hpm_ntp
    have he_cast : (e : Int) = expertIds pm := Int.toNat_of_nonneg he_nonneg
    have he_lt_numE : e < numExperts := by
      have hlt' := hrange.expert_lt pm hpm_ntp
      rw [← he_cast] at hlt'
      exact Int.ofNat_lt.mp hlt'
    have he_lt31 : e < 2 ^ 31 := lt_trans he_lt_numE hno.numExperts_lt
    -- `cn = pn * BN + j < nbn * BN ≤ N + BN - 1 < 2^31`
    have hnbnBN_le : nbn * BN ≤ N + BN - 1 := Nat.div_mul_le_self (N + BN - 1) BN
    have hcn_lt_nbnBN : cn < nbn * BN := by
      have hmul : (pn + 1) * BN ≤ nbn * BN := Nat.mul_le_mul_right BN hpn_lt_nbn
      rw [Nat.add_mul, Nat.one_mul] at hmul
      exact lt_of_lt_of_le (Nat.add_lt_add_left j.isLt (pn * BN)) hmul
    have hcn_lt31 : cn < 2 ^ 31 :=
      lt_of_lt_of_le (lt_of_lt_of_le hcn_lt_nbnBN hnbnBN_le) (Nat.le_of_lt (lt_of_le_of_lt (Nat.sub_le _ _) hno.cdiv_N_lt))
    have hpnBN_lt31 : pn * BN < 2 ^ 31 := lt_of_le_of_lt (Nat.le_add_right _ _) hcn_lt31
    have hbn_lt_N : bn < N := Nat.mod_lt cn host.posN
    have hbn_lt31 : bn < 2 ^ 31 := lt_trans hbn_lt_N hN_lt
    -- K-loop bounds
    have hkIters_lt31 : g.kIters < 2 ^ 31 := by
      unfold Shape.kIters
      exact lt_of_le_of_lt (le_trans (Nat.div_le_self _ _) (Nat.sub_le _ _)) hno.cdiv_K_lt
    have hkStep_le : iter * g.bk + jk.val ≤ g.kIters * g.bk + g.bk - 1 := by
      have hmul : iter * g.bk ≤ g.kIters * g.bk := Nat.mul_le_mul_right g.bk hiter
      have hjk : jk.val + 1 ≤ g.bk := jk.isLt
      exact Nat.le_sub_one_of_lt (lt_of_lt_of_le (Nat.add_lt_add_left jk.isLt _) (Nat.add_le_add_right hmul g.bk))
    have haK_bnd : jk.val * sak + iter * (g.bk * sak) < 2 ^ 31 := by
      have hrew : jk.val * sak + iter * (g.bk * sak) = (iter * g.bk + jk.val) * sak := by ring
      rw [hrew]
      have hle : (iter * g.bk + jk.val) * sak ≤ (g.kIters * g.bk + g.bk - 1) * sak :=
        Nat.mul_le_mul_right sak hkStep_le
      exact lt_of_le_of_lt (le_trans hle (Nat.le_add_left _ _)) hno.a_offset_lt
    have haKInit_lt31 : jk.val * sak < 2 ^ 31 := lt_of_le_of_lt (Nat.le_add_right _ _) haK_bnd
    -- B-offset bounds
    have hb_bnd : (e * sbe + jk.val * sbk + bn * sbn) + iter * (g.bk * sbk) < 2 ^ 31 := by
      have hrew : (e * sbe + jk.val * sbk + bn * sbn) + iter * (g.bk * sbk) =
          e * sbe + (iter * g.bk + jk.val) * sbk + bn * sbn := by ring
      rw [hrew]
      have h1 : e * sbe ≤ (numExperts - 1) * sbe :=
        Nat.mul_le_mul_right sbe (Nat.le_sub_one_of_lt he_lt_numE)
      have h2 : (iter * g.bk + jk.val) * sbk ≤ (g.kIters * g.bk + g.bk - 1) * sbk :=
        Nat.mul_le_mul_right sbk hkStep_le
      have h3 : bn * sbn ≤ (N - 1) * sbn :=
        Nat.mul_le_mul_right sbn (Nat.le_sub_one_of_lt hbn_lt_N)
      exact lt_of_le_of_lt (Nat.add_le_add (Nat.add_le_add h1 h2) h3) hno.b_offset_lt
    have hbInit_lt31 : e * sbe + jk.val * sbk + bn * sbn < 2 ^ 31 :=
      lt_of_le_of_lt (Nat.le_add_right _ _) hb_bnd
    have hbExpK_lt31 : e * sbe + jk.val * sbk < 2 ^ 31 :=
      lt_of_le_of_lt (Nat.le_add_right _ _) hbInit_lt31
    have hbExp_lt31 : e * sbe < 2 ^ 31 := lt_of_le_of_lt (Nat.le_add_right _ _) hbExpK_lt31
    have hbK_lt31 : jk.val * sbk < 2 ^ 31 := lt_of_le_of_lt (Nat.le_add_left _ _) hbExpK_lt31
    have hbCol_lt31 : bn * sbn < 2 ^ 31 := lt_of_le_of_lt (Nat.le_add_left _ _) hbInit_lt31
    -- C-col bound
    have hc_off : (g.M - 1) * scm + (nbn * BN - 1) * scn < 2 ^ 31 := hno.c_offset_lt
    have hcCol_lt31 : cn * scn < 2 ^ 31 := by
      have h1 : cn * scn ≤ (nbn * BN - 1) * scn :=
        Nat.mul_le_mul_right scn (Nat.le_sub_one_of_lt hcn_lt_nbnBN)
      exact lt_of_le_of_lt (le_trans h1 (Nat.le_add_left _ _)) hc_off
    -- Evaluate all common int32 intermediates
    have htmI : wrapI32 (tiledM (pm : Int).toNat) = (tm : Int) := by
      rw [Int.toNat_natCast, ← htm_cast, wrapI32_ofNat htm_lt31]
    have htmBaseI : i32Mul (tm : Int) (wrapI32 (BM : Int)) = ((tm * BM : Nat) : Int) := by
      rw [wrapI32_ofNat hno.BM_lt, i32Mul_eq]
      · exact_mod_cast rfl
      · have : (tm : Int) * (BM : Int) = ((tm * BM : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat htmBase_lt31
    have hoffsTidI : i32Add ((tm * BM : Nat) : Int) (wrapI32 (i.val : Int)) =
        ((tm * BM + i.val : Nat) : Int) := by
      rw [wrapI32_ofNat (lt_trans i.isLt hno.BM_lt), i32Add_eq]
      · exact_mod_cast rfl
      · have : ((tm * BM : Nat) : Int) + (i.val : Int) = ((tm * BM + i.val : Nat) : Int) := by
          exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat htmBM_lt31
    have hoffsTokI : wrapI32 (sortedIds ((tm * BM + i.val : Nat) : Int).toNat) = tok := by
      rw [Int.toNat_natCast, ← htok_def, wrapI32_eq_self htok_in]
    have hoffsKI : wrapI32 (jk.val : Int) = (jk.val : Int) := wrapI32_ofNat hjk_lt31
    have haKI : i32Mul (jk.val : Int) (wrapI32 (sak : Int)) = ((jk.val * sak : Nat) : Int) := by
      rw [wrapI32_ofNat hsak_lt, i32Mul_eq]
      · exact_mod_cast rfl
      · have : (jk.val : Int) * (sak : Int) = ((jk.val * sak : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat haKInit_lt31
    have hpnBaseI : i32Mul (pn : Int) (wrapI32 (BN : Int)) = ((pn * BN : Nat) : Int) := by
      rw [wrapI32_ofNat hBN_lt, i32Mul_eq]
      · exact_mod_cast rfl
      · have : (pn : Int) * (BN : Int) = ((pn * BN : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hpnBN_lt31
    have hoffsCnI : i32Add ((pn * BN : Nat) : Int) (wrapI32 (j.val : Int)) = (cn : Int) := by
      rw [wrapI32_ofNat (lt_trans j.isLt hBN_lt), i32Add_eq]
      · exact_mod_cast rfl
      · have : ((pn * BN : Nat) : Int) + (j.val : Int) = (cn : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hcn_lt31
    have hoffsBnI : i32Mod (cn : Int) (wrapI32 (N : Int)) = (bn : Int) := by
      rw [wrapI32_ofNat hN_lt, i32Mod_ofNat hcn_lt31]
    have hoffsBeI : wrapI32 (expertIds (pm : Int).toNat) = (e : Int) := by
      rw [Int.toNat_natCast, ← he_cast, wrapI32_ofNat he_lt31]
    have hbExpI : i32Mul (e : Int) (wrapI32 (sbe : Int)) = ((e * sbe : Nat) : Int) := by
      rw [wrapI32_ofNat hno.b_stride_e_lt, i32Mul_eq]
      · exact_mod_cast rfl
      · have : (e : Int) * (sbe : Int) = ((e * sbe : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hbExp_lt31
    have hbKI : i32Mul (jk.val : Int) (wrapI32 (sbk : Int)) = ((jk.val * sbk : Nat) : Int) := by
      rw [wrapI32_ofNat hsbk_lt, i32Mul_eq]
      · exact_mod_cast rfl
      · have : (jk.val : Int) * (sbk : Int) = ((jk.val * sbk : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hbK_lt31
    have hbExpKI : i32Add ((e * sbe : Nat) : Int) ((jk.val * sbk : Nat) : Int) =
        ((e * sbe + jk.val * sbk : Nat) : Int) := by
      rw [i32Add_eq]
      · exact_mod_cast rfl
      · have : ((e * sbe : Nat) : Int) + ((jk.val * sbk : Nat) : Int) =
            ((e * sbe + jk.val * sbk : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hbExpK_lt31
    have hbColI : i32Mul (bn : Int) (wrapI32 (sbn : Int)) = ((bn * sbn : Nat) : Int) := by
      rw [wrapI32_ofNat hno.b_stride_n_lt, i32Mul_eq]
      · exact_mod_cast rfl
      · have : (bn : Int) * (sbn : Int) = ((bn * sbn : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hbCol_lt31
    have hbInitI : i32Add ((e * sbe + jk.val * sbk : Nat) : Int) ((bn * sbn : Nat) : Int) =
        ((e * sbe + jk.val * sbk + bn * sbn : Nat) : Int) := by
      rw [i32Add_eq]
      · exact_mod_cast rfl
      · have : ((e * sbe + jk.val * sbk : Nat) : Int) + ((bn * sbn : Nat) : Int) =
            ((e * sbe + jk.val * sbk + bn * sbn : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hbInit_lt31
    have hkItersI : i32Cdiv (wrapI32 (g.K : Int)) (wrapI32 (g.bk : Int)) = (g.kIters : Int) := by
      rw [wrapI32_ofNat hK_lt, wrapI32_ofNat hBK_lt, i32Cdiv_ofNat g.posBk hno.cdiv_K_lt]
      rfl
    have haStepI : i32Mul (wrapI32 (g.bk : Int)) (wrapI32 (sak : Int)) = ((g.bk * sak : Nat) : Int) := by
      rw [wrapI32_ofNat hBK_lt, wrapI32_ofNat hsak_lt, i32Mul_eq]
      · exact_mod_cast rfl
      · have : (g.bk : Int) * (sak : Int) = ((g.bk * sak : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hno.a_step_lt
    have hbStepI : i32Mul (wrapI32 (g.bk : Int)) (wrapI32 (sbk : Int)) = ((g.bk * sbk : Nat) : Int) := by
      rw [wrapI32_ofNat hBK_lt, wrapI32_ofNat hsbk_lt, i32Mul_eq]
      · exact_mod_cast rfl
      · have : (g.bk : Int) * (sbk : Int) = ((g.bk * sbk : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hno.b_step_lt
    have hbIterI : i32IterAdd ((e * sbe + jk.val * sbk + bn * sbn : Nat) : Int)
        ((g.bk * sbk : Nat) : Int) iter =
        ((e * sbe + (iter * g.bk + jk.val) * sbk + bn * sbn : Nat) : Int) := by
      rw [(i32IterAdd_eq_nat _ _ iter hb_bnd).2]
      have hring : e * sbe + jk.val * sbk + bn * sbn + iter * (g.bk * sbk) =
          e * sbe + (iter * g.bk + jk.val) * sbk + bn * sbn := by ring
      rw [hring]
    have hbIter_lt31 : e * sbe + (iter * g.bk + jk.val) * sbk + bn * sbn < 2 ^ 31 := by
      have hring : e * sbe + jk.val * sbk + bn * sbn + iter * (g.bk * sbk) =
          e * sbe + (iter * g.bk + jk.val) * sbk + bn * sbn := by ring
      rwa [← hring]
    have hcColI : i32Mul (cn : Int) (wrapI32 (scn : Int)) = ((cn * scn : Nat) : Int) := by
      rw [wrapI32_ofNat hno.c_stride_n_lt, i32Mul_eq]
      · exact_mod_cast rfl
      · have : (cn : Int) * (scn : Int) = ((cn * scn : Nat) : Int) := by exact_mod_cast rfl
        rw [this]; exact inInt32_ofNat hcCol_lt31
    -- Split into 2a, 2b, 2c, 2d
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- 2a: unconditional pre-barrier & post-barrier indices
      unfold consumerIndicesI32
      dsimp only
      rw [hswiz_eq, hpm_eq_swiz, hpn_eq_swiz, htmI, htmBaseI, hoffsTidI, hoffsTokI,
        wrapI32_ofNat hno.M_lt, hoffsKI, haKI, hpnBaseI, hoffsCnI, hoffsBnI, hoffsBeI,
        hbExpI, hbKI, hbExpKI, hbColI, hbInitI, hkItersI, haStepI, hbStepI, hbIterI, hcColI,
        wrapI32_ofNat hN_lt]
      refine ⟨⟨inInt32_ofNat htm_lt31, htm_cast⟩,
        ⟨inInt32_ofNat htmBase_lt31, rfl⟩,
        ⟨inInt32_ofNat htmBM_lt31, rfl⟩,
        ⟨htok_in, rfl⟩,
        rfl,
        ⟨inInt32_ofNat hjk_lt31, rfl⟩,
        ⟨inInt32_ofNat haKInit_lt31, rfl⟩,
        ⟨inInt32_ofNat hpnBN_lt31, rfl⟩,
        ⟨inInt32_ofNat hcn_lt31, rfl⟩,
        ⟨inInt32_ofNat hbn_lt31, rfl⟩,
        ⟨inInt32_ofNat he_lt31, he_cast⟩,
        ⟨inInt32_ofNat hbExp_lt31, rfl⟩,
        ⟨inInt32_ofNat hbK_lt31, rfl⟩,
        ⟨inInt32_ofNat hbExpK_lt31, rfl⟩,
        ⟨inInt32_ofNat hbCol_lt31, rfl⟩,
        ⟨inInt32_ofNat hbInit_lt31, rfl⟩,
        ⟨inInt32_ofNat hkIters_lt31, rfl⟩,
        ⟨inInt32_ofNat hno.a_step_lt, rfl⟩,
        ⟨inInt32_ofNat hno.b_step_lt, rfl⟩,
        ⟨inInt32_ofNat hbIter_lt31, rfl⟩,
        ⟨inInt32_ofNat hcn_lt31, rfl⟩,
        ⟨inInt32_ofNat hcCol_lt31, rfl⟩,
        by simp only [Nat.cast_lt]⟩
    · -- 2b: K-loop mask `K - k * BLOCK_SIZE_K` for `iter < kIters`
      intro hiter_lt
      have hiterBK_lt_K : iter * g.bk < g.K := by
        unfold Shape.kIters at hiter_lt
        have h1 := (Nat.le_div_iff_mul_le g.posBk).mp (Nat.succ_le_of_lt hiter_lt)
        rw [Nat.succ_mul] at h1
        have hpos := g.posBk
        clear * - h1 hpos
        omega
      have hiter_lt31 : iter < 2 ^ 31 := lt_trans hiter_lt hkIters_lt31
      have hiterBK_lt31 : iter * g.bk < 2 ^ 31 := lt_trans hiterBK_lt_K hK_lt
      have hscaled : i32Mul (wrapI32 (iter : Int)) (wrapI32 (g.bk : Int)) = ((iter * g.bk : Nat) : Int) := by
        rw [wrapI32_ofNat hiter_lt31, wrapI32_ofNat hBK_lt, i32Mul_eq]
        · exact_mod_cast rfl
        · have : (iter : Int) * (g.bk : Int) = ((iter * g.bk : Nat) : Int) := by exact_mod_cast rfl
          rw [this]; exact inInt32_ofNat hiterBK_lt31
      have hrest_in : InInt32 ((g.K : Int) - ((iter * g.bk : Nat) : Int)) := by
        unfold InInt32 i32Min i32Max
        clear * - hK_lt hiterBK_lt_K
        omega
      have hrest : i32Sub (wrapI32 (g.K : Int)) ((iter * g.bk : Nat) : Int) =
          (g.K : Int) - ((iter * g.bk : Nat) : Int) := by
        rw [wrapI32_ofNat hK_lt, i32Sub_eq hrest_in]
      unfold consumerIndicesI32
      dsimp only
      rw [hscaled, hrest]
      exact ⟨⟨inInt32_ofNat hiterBK_lt31, rfl⟩, ⟨hrest_in, rfl⟩⟩
    · -- 2c: Valid token lane (`tok = t < g.M`)
      intro t ht_eq ht_lt
      have ht_lt31 : t < 2 ^ 31 := lt_trans ht_lt hno.M_lt
      have hrow_lt : t / g.topk < g.w * g.rows :=
        (Nat.div_lt_iff_lt_mul g.posTopk).mpr ht_lt
      have hrow_lt31 : t / g.topk < 2 ^ 31 := lt_of_le_of_lt (Nat.div_le_self t g.topk) ht_lt31
      have ha_bnd : (t / g.topk * sam + jk.val * sak) + iter * (g.bk * sak) < 2 ^ 31 := by
        have hrew : (t / g.topk * sam + jk.val * sak) + iter * (g.bk * sak) =
            t / g.topk * sam + (iter * g.bk + jk.val) * sak := by ring
        rw [hrew]
        have h1 : t / g.topk * sam ≤ (g.w * g.rows - 1) * sam :=
          Nat.mul_le_mul_right sam (Nat.le_sub_one_of_lt hrow_lt)
        have h2 : (iter * g.bk + jk.val) * sak ≤ (g.kIters * g.bk + g.bk - 1) * sak :=
          Nat.mul_le_mul_right sak hkStep_le
        exact lt_of_le_of_lt (Nat.add_le_add h1 h2) hno.a_offset_lt
      have haInit_lt31 : t / g.topk * sam + jk.val * sak < 2 ^ 31 :=
        lt_of_le_of_lt (Nat.le_add_right _ _) ha_bnd
      have haRowOff_lt31 : t / g.topk * sam < 2 ^ 31 :=
        lt_of_le_of_lt (Nat.le_add_right _ _) haInit_lt31
      have haIter_lt31 : t / g.topk * sam + (iter * g.bk + jk.val) * sak < 2 ^ 31 := by
        have hrew : (t / g.topk * sam + jk.val * sak) + iter * (g.bk * sak) =
            t / g.topk * sam + (iter * g.bk + jk.val) * sak := by ring
        rwa [← hrew]
      have hc_bnd : t * scm + cn * scn < 2 ^ 31 := by
        have h1 : t * scm ≤ (g.M - 1) * scm := Nat.mul_le_mul_right scm (Nat.le_sub_one_of_lt ht_lt)
        have h2 : cn * scn ≤ (nbn * BN - 1) * scn :=
          Nat.mul_le_mul_right scn (Nat.le_sub_one_of_lt hcn_lt_nbnBN)
        exact lt_of_le_of_lt (Nat.add_le_add h1 h2) hc_off
      have hcRow_lt31 : t * scm < 2 ^ 31 := lt_of_le_of_lt (Nat.le_add_right _ _) hc_bnd
      have haRowI : i32Div (t : Int) (wrapI32 (g.topk : Int)) = ((t / g.topk : Nat) : Int) := by
        rw [wrapI32_ofNat hno.topk_lt, i32Div_ofNat ht_lt31]
      have haRowOffI : i32Mul ((t / g.topk : Nat) : Int) (wrapI32 (sam : Int)) =
          ((t / g.topk * sam : Nat) : Int) := by
        rw [wrapI32_ofNat hno.a_stride_m_lt, i32Mul_eq]
        · exact_mod_cast rfl
        · have : ((t / g.topk : Nat) : Int) * (sam : Int) = ((t / g.topk * sam : Nat) : Int) := by
            exact_mod_cast rfl
          rw [this]; exact inInt32_ofNat haRowOff_lt31
      have haInitI : i32Add ((t / g.topk * sam : Nat) : Int) ((jk.val * sak : Nat) : Int) =
          ((t / g.topk * sam + jk.val * sak : Nat) : Int) := by
        rw [i32Add_eq]
        · exact_mod_cast rfl
        · have : ((t / g.topk * sam : Nat) : Int) + ((jk.val * sak : Nat) : Int) =
              ((t / g.topk * sam + jk.val * sak : Nat) : Int) := by exact_mod_cast rfl
          rw [this]; exact inInt32_ofNat haInit_lt31
      have haIterI : i32IterAdd ((t / g.topk * sam + jk.val * sak : Nat) : Int)
          ((g.bk * sak : Nat) : Int) iter =
          ((t / g.topk * sam + (iter * g.bk + jk.val) * sak : Nat) : Int) := by
        rw [(i32IterAdd_eq_nat _ _ iter ha_bnd).2]
        have hring : t / g.topk * sam + jk.val * sak + iter * (g.bk * sak) =
            t / g.topk * sam + (iter * g.bk + jk.val) * sak := by ring
        rw [hring]
      have hcRowI : i32Mul (t : Int) (wrapI32 (scm : Int)) = ((t * scm : Nat) : Int) := by
        rw [wrapI32_ofNat hno.c_stride_m_lt, i32Mul_eq]
        · exact_mod_cast rfl
        · have : (t : Int) * (scm : Int) = ((t * scm : Nat) : Int) := by exact_mod_cast rfl
          rw [this]; exact inInt32_ofNat hcRow_lt31
      have hcPtrI : i32Add ((t * scm : Nat) : Int) ((cn * scn : Nat) : Int) =
          ((t * scm + cn * scn : Nat) : Int) := by
        rw [i32Add_eq]
        · exact_mod_cast rfl
        · have : ((t * scm : Nat) : Int) + ((cn * scn : Nat) : Int) =
              ((t * scm + cn * scn : Nat) : Int) := by exact_mod_cast rfl
          rw [this]; exact inInt32_ofNat hc_bnd
      unfold consumerIndicesI32
      dsimp only
      rw [hswiz_eq, hpm_eq_swiz, hpn_eq_swiz, htmI, htmBaseI, hoffsTidI, hoffsTokI, ht_eq,
        hoffsKI, haKI, hpnBaseI, hoffsCnI, haRowI, haRowOffI, haInitI, haStepI, haIterI,
        hcRowI, hcColI, hcPtrI]
      exact ⟨⟨inInt32_ofNat hrow_lt31, rfl⟩,
        ⟨inInt32_ofNat haRowOff_lt31, rfl⟩,
        ⟨inInt32_ofNat haInit_lt31, rfl⟩,
        ⟨inInt32_ofNat haIter_lt31, rfl⟩,
        ⟨inInt32_ofNat hcRow_lt31, rfl⟩,
        ⟨inInt32_ofNat hc_bnd, rfl⟩⟩
    · -- 2d: Padded sentinel lane (`tok = -1`, `0xffffffff`)
      intro hpad
      have htdiv_cases : Int.tdiv (-1 : Int) (g.topk : Int) = -1 ∨
          Int.tdiv (-1 : Int) (g.topk : Int) = 0 := by
        by_cases h1 : g.topk = 1
        · left; rw [h1]; decide
        · right
          have hge2 : 2 ≤ g.topk := by have := g.posTopk; omega
          have hneg : Int.tdiv (-1 : Int) (g.topk : Int) = -(Int.tdiv (1 : Int) (g.topk : Int)) :=
            Int.neg_tdiv 1 (g.topk : Int)
          rw [hneg, Int.tdiv_eq_ediv_of_nonneg (by decide), Int.ediv_eq_zero_of_lt (by decide) (by omega)]
          rfl
      have hrow_in : InInt32 (Int.tdiv (-1 : Int) (g.topk : Int)) := by
        rcases htdiv_cases with h | h <;> (rw [h]; unfold InInt32 i32Min i32Max; omega)
      have haRowI : i32Div (-1 : Int) (wrapI32 (g.topk : Int)) = Int.tdiv (-1 : Int) (g.topk : Int) := by
        rw [wrapI32_ofNat hno.topk_lt]
        exact wrapI32_eq_self hrow_in
      have haRowOff_bounds : -2147483648 < Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) ∧
          Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) ≤ 0 := by
        have hsam := hno.a_stride_m_lt
        clear * - htdiv_cases hsam
        rcases htdiv_cases with h | h <;> (rw [h]; omega)
      have haRowOff_in : InInt32 (Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int)) := by
        unfold InInt32 i32Min i32Max
        clear * - haRowOff_bounds
        omega
      have haRowOffI : i32Mul (Int.tdiv (-1 : Int) (g.topk : Int)) (wrapI32 (sam : Int)) =
          Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) := by
        rw [wrapI32_ofNat hno.a_stride_m_lt, i32Mul_eq haRowOff_in]
      have haInit_in : InInt32 (Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) +
          ((jk.val * sak : Nat) : Int)) := by
        unfold InInt32 i32Min i32Max
        clear * - haRowOff_bounds haKInit_lt31
        omega
      have haInitI : i32Add (Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int))
          ((jk.val * sak : Nat) : Int) =
          Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) + ((jk.val * sak : Nat) : Int) :=
        i32Add_eq haInit_in
      have haIter_res := i32IterAdd_eq_int (Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int))
        (jk.val * sak) (g.bk * sak) iter haRowOff_bounds.1 haRowOff_bounds.2 haK_bnd
      have hring_k : jk.val * sak + iter * (g.bk * sak) = (iter * g.bk + jk.val) * sak := by ring
      have haIter_in : InInt32 (Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) +
          (((iter * g.bk + jk.val) * sak : Nat) : Int)) := by
        rw [← hring_k]; exact haIter_res.1 iter le_rfl
      have haIterI : i32IterAdd (Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) +
          ((jk.val * sak : Nat) : Int)) ((g.bk * sak : Nat) : Int) iter =
          Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) +
            (((iter * g.bk + jk.val) * sak : Nat) : Int) := by
        rw [haIter_res.2, hring_k]
      have hcRow_in : InInt32 (-(scm : Int)) := by
        have hscm := hno.c_stride_m_lt
        unfold InInt32 i32Min i32Max
        clear * - hscm
        omega
      have hcRowI : i32Mul (-1 : Int) (wrapI32 (scm : Int)) = -(scm : Int) := by
        rw [wrapI32_ofNat hno.c_stride_m_lt, i32Mul_eq (by simpa using hcRow_in)]
        clear * -
        omega
      have hcPtr_in : InInt32 (-(scm : Int) + ((cn * scn : Nat) : Int)) := by
        have hscm := hno.c_stride_m_lt
        unfold InInt32 i32Min i32Max
        clear * - hscm hcCol_lt31
        omega
      have hcPtrI : i32Add (-(scm : Int)) ((cn * scn : Nat) : Int) =
          -(scm : Int) + ((cn * scn : Nat) : Int) :=
        i32Add_eq hcPtr_in
      unfold consumerIndicesI32
      dsimp only
      rw [hswiz_eq, hpm_eq_swiz, hpn_eq_swiz, htmI, htmBaseI, hoffsTidI, hoffsTokI, hpad,
        hoffsKI, haKI, hpnBaseI, hoffsCnI, haRowI, haRowOffI, haInitI, haStepI, haIterI,
        hcRowI, hcColI, hcPtrI]
      exact ⟨⟨hrow_in, rfl⟩,
        ⟨haRowOff_in, rfl⟩,
        ⟨haInit_in, rfl⟩,
        ⟨haIter_in, rfl⟩,
        ⟨hcRow_in, rfl⟩,
        ⟨hcPtr_in, rfl⟩⟩

/-- **Composed routing-to-consumer `int32` exactness**: takes `Int32NoOverflow` for both routing
kernels plus the independent consumer-side host bounds (`N`, `K`, `BN`, `BK`, `G`, grid/swizzle,
A/B/C strides) and `HostLaunch`, discharges `ConsumerInt32NoOverflow`, `RoutingTables`, and
`RoutingTableRange` directly from `runRoutingAndSwizzleI32`, and concludes exact `int32`
agreement for every consumer intermediate (`#print_trust_assumptions`: `none`). -/
theorem routing_swizzle_i32_consumerIndices_exact
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat) (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (rank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1)))
    (hrout : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hcdivN : N + BN < 2 ^ 31)
    (hgrid : cfg.numBlockM * ((N + BN - 1) / BN) < 2 ^ 31)
    (hswiz : G * ((N + BN - 1) / BN) < 2 ^ 31)
    (hcdivK : K + bk < 2 ^ 31)
    (haOff : (cfg.tpSize * cfg.rows - 1) * sam + (((K + bk - 1) / bk) * bk + bk - 1) * sak < 2 ^ 31)
    (haM : sam < 2 ^ 31) (haStep : bk * sak < 2 ^ 31)
    (hbOff : (cfg.numExperts - 1) * sbe + (((K + bk - 1) / bk) * bk + bk - 1) * sbk + (N - 1) * sbn < 2 ^ 31)
    (hbE : sbe < 2 ^ 31) (hbStep : bk * sbk < 2 ^ 31) (hbN : sbn < 2 ^ 31)
    (hcOff : (cfg.M - 1) * scm + (((N + BN - 1) / BN) * BN - 1) * scn < 2 ^ 31)
    (hcM : scm < 2 ^ 31) (hcN : scn < 2 ^ 31)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hvalid : ValidTopkIds cfg topkIds)
    (hrank : rank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg topkIds ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1) schedSwiz)
    (pid : Nat) (hlt : pid < cfg.numBlockM * ((N + BN - 1) / BN))
    (i : Fin cfg.tileSizeM) (j : Fin BN) (jk : Fin bk) (iter : Nat)
    (hiter : iter ≤ (cfg.toShape K bk posBk).kIters) :
    let g := cfg.toShape K bk posBk
    let resI := runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
    let nbn := (N + BN - 1) / BN
    let pm := (swizzle cfg.numBlockM nbn G pid).1
    let pn := (swizzle cfg.numBlockM nbn G pid).2
    let out := consumerIndicesI32 g cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn cfg.numBlockM
      resI.2.ntiles resI.2.tiledM resI.1 resI.2.expertIds pid i j jk iter
    ConsumerInt32NoOverflow g cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn cfg.numBlockM
      cfg.numExperts ∧
    (InInt32 out.pidMI32 ∧ out.pidMI32 = (pm : Int)) ∧
    (InInt32 out.pidNI32 ∧ out.pidNI32 = (pn : Int)) ∧
    out.runsTile = decide (pm < ntilesPad cfg topkIds) ∧
    (pm < ntilesPad cfg topkIds →
      let tm := (resI.2.tiledM pm).toNat
      let tok := resI.1 (tm * cfg.tileSizeM + i.val)
      let e := (resI.2.expertIds pm).toNat
      let cn := pn * BN + j.val
      (InInt32 out.offsTokenIdI32 ∧ out.offsTokenIdI32 = ((tm * cfg.tileSizeM + i.val : Nat) : Int)) ∧
      (InInt32 out.offsTokenI32 ∧ out.offsTokenI32 = tok) ∧
      (InInt32 out.offsBnI32 ∧ out.offsBnI32 = ((cn % N : Nat) : Int)) ∧
      (InInt32 out.bPtrIterOffI32 ∧
        out.bPtrIterOffI32 = ((e * sbe + (iter * bk + jk.val) * sbk + (cn % N) * sbn : Nat) : Int)) ∧
      (InInt32 out.offsCnI32 ∧ out.offsCnI32 = (cn : Int)) ∧
      ((∃ t < g.M, tok = (t : Int) ∧
          InInt32 out.aPtrIterOffI32 ∧
          out.aPtrIterOffI32 = ((t / g.topk * sam + (iter * bk + jk.val) * sak : Nat) : Int) ∧
          InInt32 out.cPtrOffI32 ∧
          out.cPtrOffI32 = ((t * scm + cn * scn : Nat) : Int)) ∨
       (tok = -1 ∧
          InInt32 out.aPtrIterOffI32 ∧
          out.aPtrIterOffI32 =
            Int.tdiv (-1 : Int) (g.topk : Int) * (sam : Int) +
              (((iter * bk + jk.val) * sak : Nat) : Int) ∧
          InInt32 out.cPtrOffI32 ∧
          out.cPtrOffI32 = -(scm : Int) + ((cn * scn : Nat) : Int)))) := by
  dsimp only
  have hcno := ConsumerInt32NoOverflow.of_routingInt32NoOverflow hrout K bk posBk BN G N sam sak
    sbe sbk sbn scm scn hcdivN hgrid hswiz hcdivK haOff haM haStep hbOff hbE hbStep hbN hcOff hcM hcN
  obtain ⟨hntI, hrt, htr, hvp⟩ :=
    routing_swizzle_i32_discharges_tableRange cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter schedSwiz hrout hvalid hrank hposL hdvd hpow2 hHist
      hScatter hSwiz
  have htoNat : (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.ntiles.toNat =
      ntilesPad cfg topkIds := by
    rw [hntI, Int.toNat_natCast]
  rw [htoNat] at hrt htr hvp
  have hex := consumerIndices_int32_exact (cfg.toShape K bk posBk) cfg.tileSizeM BN G N sam sak
    sbe sbk sbn scm scn cfg.numBlockM (ntilesPad cfg topkIds) cfg.numExperts
    (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.tiledM
    (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).1
    (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.expertIds
    topkIds hcno host hrt htr pid hlt i j jk iter hiter
  rw [← hntI] at hex
  refine ⟨hcno, hex.1.2.2.2.2.2.2.2.2.2.2.2.1, hex.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    hex.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2, fun hpm => ?_⟩
  obtain ⟨h2a, -, h2c, h2d⟩ := hex.2 hpm
  refine ⟨h2a.2.2.1, h2a.2.2.2.1, h2a.2.2.2.2.2.2.2.2.2.1,
    h2a.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    h2a.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ?_⟩
  rcases hvp _ hpm i.val i.isLt with ⟨h0, hltM⟩ | hpad
  · left
    obtain ⟨t, ht⟩ := Int.eq_ofNat_of_zero_le h0
    have ht_lt : t < (cfg.toShape K bk posBk).M := by
      rw [ht] at hltM; exact Int.ofNat_lt.mp hltM
    obtain ⟨-, -, -, haIter, -, hcPtr⟩ := h2c t ht ht_lt
    exact ⟨t, ht_lt, ht, haIter.1, haIter.2, hcPtr.1, hcPtr.2⟩
  · right
    obtain ⟨-, -, -, haIter, -, hcPtr⟩ := h2d hpad
    exact ⟨hpad, haIter.1, haIter.2, hcPtr.1, hcPtr.2⟩

#axiomsClean consumerIndices_int32_exact
#axiomsClean routing_swizzle_i32_consumerIndices_exact

/--
info: Trust assumptions used by consumerIndices_int32_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions consumerIndices_int32_exact

/--
info: Trust assumptions used by routing_swizzle_i32_consumerIndices_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_i32_consumerIndices_exact

/-! ## Section 4: Link to the lowered consumer code (`Fixed.kernel`) -/

/-- **Link to lowered `Fixed.kernel`**: connects `consumerIndicesI32` directly to the lowered
statement lists of `Fixed.kernel` via existing `source_top`, `source_pre`, `source_post`,
`top_run`, `pre_run`, `step_advance`, `ev_kRest`, and `consumer_tile` (without changing any
signed definition).

Specifically, for every CTA `pid < num_block_m * cdiv(N, BLOCK_SIZE_N)` running `Fixed.kernel`:
- `source_top`, `source_pre`, and `source_post` identify `topStmts`, `preStmts`, and `postStmts`
  as the exact lowered code nodes of `Fixed.kernel`.
- `top_run` assigns `pid_m`, `pid_n`, and `topCond` identically to `out.pidMI32`, `out.pidNI32`,
  and `out.runsTile`.
- When `pm < ntp`, `pre_run` assigns `offs_be`, `offs_k`, `offs_bn`, `offs_token`, `token_mask`,
  and `a_ptrs` identically to `out.offsBeI32`, `out.offsKI32`, `out.offsBnI32`, `out.offsTokenI32`,
  `out.tokenMaskI32`, and `out.aPtrInitOffI32` (on valid token lanes), and `postStmts[0]` computes
  `b_ptrs` identically to `out.bPtrInitOffI32`.
- Advancing `a_ptrs` and `b_ptrs` by `iter ≤ g.kIters` loop steps (`shift _ (iter * (BK * stride))`,
  matching `step_advance` in `Consumer.lean`) yields `out.aPtrIterOffI32.toNat` and
  `out.bPtrIterOffI32.toNat`; `ev_kRest` matches `out.kRestI32` for every `iter < g.kIters`.
- `consumer_tile` stores to C cell `out.cPtrOffI32.toNat` (matching `cOff`), with `offs_cn` equal
  to `out.offsCnI32` and `c_mask` equal to `out.cMaskI32`. -/
theorem consumerIndices_int32_matches_lowered
    (σ : DistState) (cta : Cta) (g : Shape)
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm pid ntp numExperts : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (hno : ConsumerInt32NoOverflow g BM BN G N sam sak sbe sbk sbn scm scn nbm numExperts)
    (host : HostLaunch g BN G N scm scn)
    (hpid : (σ.view (.cta cta)).pids 0 = pid)
    (hnp : (σ.view (.cta cta)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hlt : pid < nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ.view (.cta cta)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ.view (.cta cta)) tiled)
      (tbl (σ.view (.cta cta)) sorted) (tbl (σ.view (.cta cta)) experts) expertOf)
    (hrange : RoutingTableRange BM ntp nbm numExperts (tbl (σ.view (.cta cta)) tiled)
      (tbl (σ.view (.cta cta)) sorted) (tbl (σ.view (.cta cta)) experts))
    (hgather : Gathered g x r (bufOf (σ.view (.cta cta)) a sam sak))
    (i : Fin BM) (j : Fin BN) (jk : Fin g.bk) (iter : Nat) (hiter : iter ≤ g.kIters) :
    let body := Fixed.kernel a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk
      g.M N g.K sam sak sbe sbk sbn scm scn
    let nbn := (N + BN - 1) / BN
    let pm := (swizzle nbm nbn G pid).1
    let pn := (swizzle nbm nbn G pid).2
    let sp := σ.view (.cta cta)
    let out := consumerIndicesI32 g BM BN G N sam sak sbe sbk sbn scm scn nbm (ntp : Int)
      (tbl sp tiled) (tbl sp sorted) (tbl sp experts) pid i j jk iter
    -- Lowered body nodes match `topStmts`, `preStmts`, `postStmts` (`source_top`, `source_pre`, `source_post`)
    (∃ nodes, body.nodes = [.code (topStmts ntiles BN G N), .branch topCond nodes []]) ∧
    guarded body 0 = preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak ∧
    guarded body 2 = postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn ∧
    -- Top code execution (`top_run`) agrees with `out.pidMI32`, `out.pidNI32`, `out.runsTile`
    ∃ s0, stepStmts (topStmts ntiles BN G N) sp = some s0 ∧
      s0.regs .int [] "pid_m" = some (Tile.scalar out.pidMI32) ∧
      s0.regs .int [] "pid_n" = some (Tile.scalar out.pidNI32) ∧
      s0.regs .bool [] topCond = some (Tile.scalar out.runsTile) ∧
      (pm < ntp →
        -- Pre-barrier execution (`pre_run`) agrees with `out`
        ∃ s1 aP,
          stepStmts (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak) s0 = some s1 ∧
          s1.regs .int [] "offs_be" = some (Tile.scalar out.offsBeI32) ∧
          s1.regs .nat [g.bk] "offs_k" = some (Tile.vec fun k => k.val) ∧
          (((Tile.vec (dtype := .nat) (fun k : Fin g.bk => k.val)).data (jk, PUnit.unit) : Nat) : Int) = out.offsKI32 ∧
          (∃ bnTile : Tile .int [BN],
            s1.regs .int [BN] "offs_bn" = some bnTile ∧
            bnTile.data (j, PUnit.unit) = out.offsBnI32) ∧
          (∃ tokTile' : Tile .int [BM],
            s1.regs .int [BM] "offs_token" = some tokTile' ∧
            tokTile'.data (i, PUnit.unit) = out.offsTokenI32) ∧
          (∃ maskTile' : Tile .bool [BM],
            s1.regs .bool [BM] "token_mask" = some maskTile' ∧
            maskTile'.data (i, PUnit.unit) = out.tokenMaskI32) ∧
          s1.regs .ptr [BM, g.bk] "a_ptrs" = some aP ∧
          -- Post-barrier `b_ptrs` (statement 0 of `postStmts`) agrees with `out.bPtrInitOffI32` and `out.bPtrIterOffI32`
          (∃ s1b bP,
            stepStmt ((postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)[0]'(by simp [postStmts])) s1 =
              some s1b ∧
            s1b.regs .ptr [g.bk, BN] "b_ptrs" = some bP ∧
            bP.data (jk, j, PUnit.unit) = (b, out.bPtrInitOffI32.toNat) ∧
            (shift bP (iter * (g.bk * sbk))).data (jk, j, PUnit.unit) = (b, out.bPtrIterOffI32.toNat)) ∧
          -- K-loop `kRest` (`ev_kRest`) agrees with `out.kRestI32` for `iter < g.kIters`
          (iter < g.kIters →
            evalOp (kRest g.bk g.K) (s1.setReg "k" .int [] (Tile.scalar (iter : Int))) =
              some (Tile.scalar out.kRestI32)) ∧
          -- On valid token lanes (`t < g.M`), `a_ptrs`, `shift aP`, and `consumer_tile`'s C store address match `out`
          (∀ t : Fin g.M,
            tbl sp sorted ((tbl sp tiled pm).toNat * BM + i.val) = (t.val : Int) →
            aP.data (i, jk, PUnit.unit) = (a, out.aPtrInitOffI32.toNat) ∧
            (shift aP (iter * (g.bk * sak))).data (i, jk, PUnit.unit) = (a, out.aPtrIterOffI32.toNat) ∧
            cOff (tokTile sp sorted tiled BM pm) scm scn pn i j = out.cPtrOffI32.toNat ∧
            (pn * BN + j.val < N →
              ∃ σ1 σ2,
                (Segment.ofStmts (.cta cta)
                  (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run
                    (σ.setView (.cta cta) s0) = some σ1 ∧
                (Segment.ofStmts (.cta cta)
                  (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).run σ1 = some σ2 ∧
                (σ2.view (.cta cta)).mem c out.cPtrOffI32.toNat =
                  MemCell.of .fp16 (some (expected g x r (wOf sp b sbe sbk sbn) expertOf t
                    out.offsCnI32.toNat))))) := by
  dsimp only
  set sp := σ.view (.cta cta) with hsp_def
  set nbn := (N + BN - 1) / BN with hnbn_def
  set pm := (swizzle nbm nbn G pid).1 with hpm_def
  set pn := (swizzle nbm nbn G pid).2 with hpn_def
  set out := consumerIndicesI32 g BM BN G N sam sak sbe sbk sbn scm scn nbm (ntp : Int)
    (tbl sp tiled) (tbl sp sorted) (tbl sp experts) pid i j jk iter with hout_def
  have hex := consumerIndices_int32_exact g BM BN G N sam sak sbe sbk sbn scm scn nbm ntp numExperts
    (tbl sp tiled) (tbl sp sorted) (tbl sp experts) expertOf hno host hroute hrange pid hlt i j jk
    iter hiter
  obtain ⟨s0, htop, hmem0, -, hpm0, hpn0, hcond0⟩ :=
    top_run sp ntiles BN G N nbm pid host.posN host.posBN host.posG hpid hnp hlt
  refine ⟨source_top a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk
      g.M N g.K sam sak sbe sbk sbn scm scn,
    source_pre a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk
      g.M N g.K sam sak sbe sbk sbn scm scn,
    source_post a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk
      g.M N g.K sam sak sbe sbk sbn scm scn,
    s0, htop, ?_, ?_, ?_, ?_⟩
  · rw [hpm0, hex.1.2.2.2.2.2.2.2.2.2.2.2.1.2]
  · rw [hpn0, hex.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2]
  · rw [hcond0, hntp, hex.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    simp only [Nat.cast_lt]
  · intro hpm_ntp
    obtain ⟨h2a, h2b, h2c, -⟩ := hex.2 hpm_ntp
    have htbl0 := tbl_congr hmem0
    have htile0 : 0 ≤ tbl s0 tiled pm := by rw [htbl0]; exact hroute.tiled_nonneg pm hpm_ntp
    obtain ⟨s1, hpre, hmem1, -, -, hbe1, hok1, hbn1, htok1, htm1, aP, haPr1, -, haP1⟩ :=
      pre_run s0 a sorted experts tiled BM BN g.bk g.topk g.M N sam sak pm pn hpm0 hpn0 htile0 g.posTopk host.posN
    have htok_eq : tokTile s0 sorted tiled BM pm = tokTile sp sorted tiled BM pm := by
      apply Tile.ext; intro x; simp [tokTile, htbl0]
    -- Statement 0 of `postStmts`: `b_ptrs` assignment
    let bP : Tile .ptr [g.bk, BN] :=
      ⟨fun y => (b, (tbl sp experts pm).toNat * sbe + y.1.val * sbk + ((pn * BN + y.2.1.val) % N) * sbn)⟩
    have hbe_nat : s1.regs .int [] "offs_be" =
        some (Tile.scalar (((tbl sp experts pm).toNat : Nat) : Int)) := by
      rw [hbe1, htbl0, Int.toNat_of_nonneg (hroute.expert_nonneg pm hpm_ntp)]
    have hb_step : stepStmt ((postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)[0]'(by simp [postStmts])) s1 =
        some (s1.setReg "b_ptrs" .ptr [g.bk, BN] bP) := by
      apply stepStmt_assign_eq_some
      simp only [postStmts, List.getElem_cons_zero, evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat,
        evalOp_add, evalOp_mul, evalOp_ref, hbe_nat, hok1, hbn1, ev_cni_col, evalOp_expandDim,
        ev_expand_row, ev_constInt, Option.bind_eq_bind, Option.bind_some]
      apply congrArg some
      apply Tile.ext
      intro y
      show (Region.cast b, 0 + ((((tbl sp experts pm).toNat : Nat) : Int) * (sbe : Int) +
          ((y.1.val : Nat) : Int) * (sbk : Int) +
          ((((pn * BN + y.2.1.val) % N : Nat) : Int) * (sbn : Int))).toNat) =
        (b, (tbl sp experts pm).toNat * sbe + y.1.val * sbk + ((pn * BN + y.2.1.val) % N) * sbn)
      rw [toNat_eq (y := (tbl sp experts pm).toNat * sbe + y.1.val * sbk + ((pn * BN + y.2.1.val) % N) * sbn)
        (by push_cast; ring), Nat.zero_add]
      rfl
    refine ⟨s1, aP, hpre, ?_, hok1, ?_, ⟨_, hbn1, ?_⟩, ⟨_, htok1, ?_⟩, ⟨_, htm1, ?_⟩, haPr1,
      ⟨s1.setReg "b_ptrs" .ptr [g.bk, BN] bP, bP, hb_step, BlockState.setReg_same _ _ _ _ _, ?_, ?_⟩,
      ?_, ?_⟩
    · rw [hbe1, htbl0, h2a.2.2.2.2.2.2.2.2.2.2.1.2]
    · exact h2a.2.2.2.2.2.1.2.symm
    · exact h2a.2.2.2.2.2.2.2.2.2.1.2.symm
    · rw [htok_eq]
      exact h2a.2.2.2.1.2.symm
    · rw [htok_eq]
      exact h2a.2.2.2.2.1.symm
    · show (b, (tbl sp experts pm).toNat * sbe + jk.val * sbk + ((pn * BN + j.val) % N) * sbn) =
          (b, out.bPtrInitOffI32.toNat)
      rw [h2a.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2, Int.toNat_natCast]
    · show (b, (tbl sp experts pm).toNat * sbe + jk.val * sbk + ((pn * BN + j.val) % N) * sbn +
          iter * (g.bk * sbk)) = (b, out.bPtrIterOffI32.toNat)
      rw [h2a.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2, Int.toNat_natCast]
      congr 1; ring
    · intro hiter_lt
      have hiterBK_le : iter * g.bk ≤ g.K := by
        unfold Shape.kIters at hiter_lt
        have h1 := (Nat.le_div_iff_mul_le g.posBk).mp (Nat.succ_le_of_lt hiter_lt)
        rw [Nat.succ_mul] at h1; omega
      have hK_lt : g.K < 2147483648 := by have := hno.cdiv_K_lt; omega
      rw [ev_kRest _ g.bk g.K iter (BlockState.setReg_same _ _ _ _ _) hiterBK_le hK_lt,
        (h2b hiter_lt).2.2]
    · intro t ht
      obtain ⟨-, -, haInit, haIter, -, hcPtr⟩ := h2c t.val ht t.isLt
      have htok_i : (tokTile s0 sorted tiled BM pm).data (i, PUnit.unit) = (t.val : Int) := by
        rw [htok_eq]; exact ht
      have h0_i : 0 ≤ (tokTile s0 sorted tiled BM pm).data (i, PUnit.unit) := by
        rw [htok_i]; exact Int.natCast_nonneg t.val
      have haP_i := haP1 i jk h0_i
      rw [htok_i, Int.toNat_natCast] at haP_i
      have haInit_nat : out.aPtrInitOffI32.toNat = t.val / g.topk * sam + jk.val * sak := by
        rw [haInit.2, Int.toNat_natCast]
      have haIter_nat : out.aPtrIterOffI32.toNat =
          t.val / g.topk * sam + (iter * g.bk + jk.val) * sak := by
        rw [haIter.2, Int.toNat_natCast]
      have hcPtr_nat : out.cPtrOffI32.toNat = t.val * scm + (pn * BN + j.val) * scn := by
        rw [hcPtr.2, Int.toNat_natCast]
      have hcn_nat : out.offsCnI32.toNat = pn * BN + j.val := by
        rw [h2a.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2, Int.toNat_natCast]
      refine ⟨by rw [haP_i, haInit_nat], ?_, ?_, ?_⟩
      · show ((aP.data (i, jk, PUnit.unit)).1, (aP.data (i, jk, PUnit.unit)).2 + iter * (g.bk * sak)) =
          (a, out.aPtrIterOffI32.toNat)
        rw [haP_i, haIter_nat]
        simp only [Prod.mk.injEq, true_and]
        ring
      · rw [hcPtr_nat]
        simp only [cOff, tokTile, ht]
        exact toNat_eq (by push_cast; ring)
      · intro hj_lt
        have hv0 := DistState.view_setView_after_stepStmts (c := cta) rfl σ _ htop
        have hmem_v0 : ((σ.setView (.cta cta) s0).view (.cta cta)).mem = sp.mem := by
          rw [hv0, hmem0]
        obtain ⟨σ1, σ2, hseg1, hseg2, -, hstore⟩ :=
          consumer_tile (σ.setView (.cta cta) s0) cta g a b c sorted experts tiled BM BN N sam sak
            sbe sbk sbn scm scn pm pn ntp nbm x r expertOf
            (by rw [hv0]; exact hpm0) (by rw [hv0]; exact hpn0) hpm_ntp
            (by rw [tbl_congr hmem_v0]; exact hroute)
            host.layout host.sizeBound
            (by rw [bufOf_congr hmem_v0]; exact hgather)
            (KTileDivides.of_hostCheck g host.hostCheck) host.posN
        refine ⟨σ1, σ2, hseg1, hseg2, ?_⟩
        have hst := hstore i j t (by rw [tbl_congr hmem_v0]; exact ht) hj_lt
        rw [wOf_congr hmem_v0] at hst
        rw [hcPtr_nat, hcn_nat]
        exact hst

#axiomsClean consumerIndices_int32_matches_lowered

/--
info: Trust assumptions used by consumerIndices_int32_matches_lowered:
  none
-/
#guard_msgs in
#print_trust_assumptions consumerIndices_int32_matches_lowered

/-! ## Section 5: Non-vacuous concrete witnesses & sharp boundary counterexamples -/

/-- `launch_instance` / `cta_instance` / Lane-fixture geometry (`w = 2, rows = 1, K = 1, topk = 1,
bk = 1`, `BM = BN = G = N = 1`, `nbm = 2, numExperts = 1`, all strides `= 1`) satisfies
`ConsumerInt32NoOverflow`. -/
theorem fixture_consumerInt32NoOverflow :
    ConsumerInt32NoOverflow fixture 1 1 1 1 1 1 1 1 1 1 1 2 1 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide

/-- `tileState` routing tables (`tiled_m = [0, 1]`, `sorted_token_ids = [0, 1]`, `expert_ids = [0, 0]`)
satisfy `RoutingTableRange` for `BM = 1, ntilesPad = 2, numBlockM = 2, numExperts = 1`. -/
theorem tileState_tableRange :
    RoutingTableRange 1 2 2 1 (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR) := by
  have hne : expertsR ≠ tiledR ∧ expertsR ≠ sortedR := by decide
  refine ⟨fun pm hpm => ?_, fun pm hpm => ?_, fun pm hpm i hi => ?_⟩
  · rw [tbl_tileState]; split_ifs <;> decide
  · rw [tbl_tileState, if_neg (by simp [hne.1, hne.2])]; decide
  · rw [tbl_tileState]; split_ifs <;> unfold InInt32 i32Min i32Max <;> omega

/-- **Non-vacuous positive witness 1 (`launch_instance` / `cta_instance` / Lane fixture)**:
proves the two-PE, `ntiles_pad = 2` fixture satisfies `ConsumerInt32NoOverflow`, instantiates
`consumerIndices_int32_exact` and `consumerIndices_int32_matches_lowered` on program `pid = 1`
(slot `1`, the peer PE's token), and checks concrete readback values — including C offset `1`
matching `cta_instance`'s store to `(⟨"c"⟩, 1)` — with zero trust assumptions. -/
theorem fixture_consumerIndices_int32_witness :
    let out0 := consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 2
      (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    let out1 := consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 2
      (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 1
    ConsumerInt32NoOverflow fixture 1 1 1 1 1 1 1 1 1 1 1 2 1 ∧
    -- Concrete readback on program `pid = 1` (slot 1, peer PE's token)
    out0.pidMI32 = 1 ∧ out0.pidNI32 = 0 ∧ out0.runsTile = Bool.true ∧
    out0.tiledMI32 = 1 ∧ out0.offsTokenIdI32 = 1 ∧ out0.offsTokenI32 = 1 ∧
    out0.tokenMaskI32 = Bool.true ∧ out0.offsKI32 = 0 ∧
    out0.aPtrInitOffI32 = 1 ∧ out1.aPtrIterOffI32 = 2 ∧
    out0.offsBnI32 = 0 ∧ out0.offsBeI32 = 0 ∧
    out0.bPtrInitOffI32 = 0 ∧ out1.bPtrIterOffI32 = 1 ∧
    out0.kItersI32 = 1 ∧ out0.kRestI32 = 1 ∧
    out0.offsCnI32 = 0 ∧ out0.cPtrOffI32 = 1 ∧ out0.cMaskI32 = Bool.true ∧
    -- Matches `cta_instance`'s lowered execution storing to C offset `out0.cPtrOffI32.toNat = 1`
    ∃ σ0, (Segment.ofStmts (.cta ⟨0, [1]⟩) (topStmts ntilesR 1 1 1)).run (DistState.single gridState) = some σ0 ∧
      (σ0.view (.cta ⟨0, [1]⟩)).regs .bool [] topCond = some (Tile.scalar out0.runsTile) ∧
      ∃ σ1 σ2,
        (Segment.ofStmts (.cta ⟨0, [1]⟩) (preStmts ⟨"a"⟩ sortedR expertsR tiledR 1 1 1 1 2 1 1 1)).run σ0 = some σ1 ∧
        (Segment.ofStmts (.cta ⟨0, [1]⟩) (postStmts ⟨"b"⟩ ⟨"c"⟩ 1 1 1 1 1 1 1 1 1 1 1)).run σ1 = some σ2 ∧
        (σ2.view (.cta ⟨0, [1]⟩)).mem ⟨"c"⟩ out0.cPtrOffI32.toNat =
          MemCell.of .fp16 (some (expected fixture
            (fun q ik => bufOf gridState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0
            (wOf gridState ⟨"b"⟩ 1 1 1) (fun _ => 0) peerSlot 0)) := by
  dsimp only
  have host : HostLaunch fixture 1 1 1 1 1 :=
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  have hex0 := consumerIndices_int32_exact fixture 1 1 1 1 1 1 1 1 1 1 1 2 2 1
    (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR) (fun _ => 0)
    fixture_consumerInt32NoOverflow host tileState_routing tileState_tableRange
    1 (by decide) ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0 (by decide)
  have hex1 := consumerIndices_int32_exact fixture 1 1 1 1 1 1 1 1 1 1 1 2 2 1
    (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR) (fun _ => 0)
    fixture_consumerInt32NoOverflow host tileState_routing tileState_tableRange
    1 (by decide) ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 1 (by decide)
  have ht1 : tbl tileState tiledR 1 = 1 := by rw [tbl_tileState]; decide
  have hs1 : tbl tileState sortedR 1 = 1 := by rw [tbl_tileState]; decide
  have he1 : tbl tileState expertsR 1 = 0 := by rw [tbl_tileState]; decide
  have hpm1 : (swizzle 2 ((1 + 1 - 1) / 1) 1 1).1 = 1 := by decide
  have hpn0 : (swizzle 2 ((1 + 1 - 1) / 1) 1 1).2 = 0 := by decide
  obtain ⟨h2a0, h2b0, h2c0, -⟩ := hex0.2 (by rw [hpm1]; decide)
  obtain ⟨h2a1, -, h2c1, -⟩ := hex1.2 (by rw [hpm1]; decide)
  have htok1 : tbl tileState sortedR ((tbl tileState tiledR (swizzle 2 ((1 + 1 - 1) / 1) 1 1).1).toNat * 1 + 0) =
      ((1 : Nat) : Int) := by
    rw [hpm1, ht1]; simpa using hs1
  obtain ⟨-, -, haInit0, -, -, hcPtr0⟩ := h2c0 1 htok1 (by decide)
  obtain ⟨-, -, -, haIter1, -, -⟩ := h2c1 1 htok1 (by decide)
  have hruns : (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int)
      (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0).runsTile = Bool.true := by
    rw [hex0.1.2.2.2.2.2.2.2.2.2.2.2.2.2.2, hpm1]; decide
  have hcPtr_val : (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int)
      (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0).cPtrOffI32 = 1 := by
    rw [hcPtr0.2, hpn0]; decide
  refine ⟨fixture_consumerInt32NoOverflow,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).pidMI32 = 1
       rw [hex0.1.2.2.2.2.2.2.2.2.2.2.2.1.2, hpm1]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).pidNI32 = 0
       rw [hex0.1.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2, hpn0]; rfl,
    hruns,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).tiledMI32 = 1
       rw [h2a0.1.2, hpm1, ht1],
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).offsTokenIdI32 = 1
       rw [h2a0.2.2.1.2, hpm1, ht1]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).offsTokenI32 = 1
       rw [h2a0.2.2.2.1.2, htok1]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).tokenMaskI32 = Bool.true
       rw [h2a0.2.2.2.2.1, htok1]; decide,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).offsKI32 = 0
       rw [h2a0.2.2.2.2.2.1.2]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).aPtrInitOffI32 = 1
       rw [haInit0.2]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).aPtrIterOffI32 = 2
       rw [haIter1.2]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).offsBnI32 = 0
       rw [h2a0.2.2.2.2.2.2.2.2.2.1.2, hpn0]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).offsBeI32 = 0
       rw [h2a0.2.2.2.2.2.2.2.2.2.2.1.2, hpm1, he1],
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).bPtrInitOffI32 = 0
       rw [h2a0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2, hpm1, hpn0, he1]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).bPtrIterOffI32 = 1
       rw [h2a1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2, hpm1, hpn0, he1]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).kItersI32 = 1
       rw [h2a0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).kRestI32 = 1
       rw [(h2b0 (by decide)).2.2]; rfl,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).offsCnI32 = 0
       rw [h2a0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.2, hpn0]; rfl,
    hcPtr_val,
    by change (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 ((2 : Nat) : Int) _ _ _ _ _ _ _ _).cMaskI32 = Bool.true
       rw [h2a0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2, htok1, hpn0]; decide,
    ?_⟩
  have hruns' : (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 2
      (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0).runsTile = Bool.true := hruns
  have hcPtr_val' : (consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 2
      (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0).cPtrOffI32 = 1 := hcPtr_val
  rw [hruns', hcPtr_val']
  exact cta_instance

/-- **Non-vacuous positive witness 2 (`demoCfg` / `demoI32Res`)**: discharges
`ConsumerInt32NoOverflow` directly from `Int32NoOverflow demoCfg 2 4` via
`routing_swizzle_i32_consumerIndices_exact` (non-identity `tiled_m = [1, 0, 2]`, `ntiles = 3`),
checking both a valid slot lane (`pid = 2, i = 0`, slot `3`, `cPtrOffI32 = 3`) and a `-1` padded
lane (`pid = 2, i = 1`, `offsTokenI32 = -1`, `cPtrOffI32 = -1`, `cMaskI32 = false`). -/
theorem demo_routing_consumer_int32_witness :
    let outValid := consumerIndicesI32 (demoCfg.toShape 1 1 (by decide)) demoCfg.tileSizeM 1 1 1
      1 1 1 1 1 1 1 demoCfg.numBlockM demoI32Res.2.ntiles demoI32Res.2.tiledM demoI32Res.1
      demoI32Res.2.expertIds 2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    let outPad := consumerIndicesI32 (demoCfg.toShape 1 1 (by decide)) demoCfg.tileSizeM 1 1 1
      1 1 1 1 1 1 1 demoCfg.numBlockM demoI32Res.2.ntiles demoI32Res.2.tiledM demoI32Res.1
      demoI32Res.2.expertIds 2 ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    ConsumerInt32NoOverflow (demoCfg.toShape 1 1 (by decide)) demoCfg.tileSizeM 1 1 1
      1 1 1 1 1 1 1 demoCfg.numBlockM demoCfg.numExperts ∧
    outValid.runsTile = Bool.true ∧ outValid.offsTokenI32 = 3 ∧ outValid.aPtrIterOffI32 = 3 ∧
    outValid.cPtrOffI32 = 3 ∧ outValid.cMaskI32 = Bool.true ∧
    outPad.runsTile = Bool.true ∧ outPad.offsTokenI32 = -1 ∧ outPad.aPtrIterOffI32 = -1 ∧
    outPad.cPtrOffI32 = -1 ∧ outPad.cMaskI32 = Bool.false := by
  dsimp only
  have host : HostLaunch (demoCfg.toShape 1 1 (by decide)) 1 1 1 1 1 :=
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  have hv := routing_swizzle_i32_consumerIndices_exact demoCfg 1 1 (by decide) 1 1 1
    1 1 1 1 1 1 1 demoTopkIds demoStale demoSwizStale 1 2 4 demoSchedA demoSchedA demoSwizSched
    demo_int32NoOverflow (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) host demoTopkIds_valid (by decide) (by decide) (by decide)
    (by rw [demo_ntilesPad_eq]; decide) demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
    2 (by decide) ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0 (by decide)
  refine ⟨hv.1, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide

#axiomsClean fixture_consumerInt32NoOverflow
#axiomsClean tileState_tableRange
#axiomsClean fixture_consumerIndices_int32_witness
#axiomsClean demo_routing_consumer_int32_witness

/--
info: Trust assumptions used by fixture_consumerInt32NoOverflow:
  none
-/
#guard_msgs in
#print_trust_assumptions fixture_consumerInt32NoOverflow

/--
info: Trust assumptions used by tileState_tableRange:
  none
-/
#guard_msgs in
#print_trust_assumptions tileState_tableRange

/--
info: Trust assumptions used by fixture_consumerIndices_int32_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions fixture_consumerIndices_int32_witness

/--
info: Trust assumptions used by demo_routing_consumer_int32_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions demo_routing_consumer_int32_witness

/-! ### Sharp boundary pair & load-bearing overflow counterexamples -/

/-- Three-slot shape (`w = 3, rows = 1, K = 1, topk = 1, bk = 1`, `M = 3`). -/
def shapeM3 : Shape where
  w := 3
  rows := 1
  K := 1
  topk := 1
  bk := 1
  posTopk := by decide
  posBk := by decide

/-- Two-K-step shape (`w = 2, rows = 1, K = 2, topk = 1, bk = 1`, `M = 2, kIters = 2`). -/
def shapeK2 : Shape where
  w := 2
  rows := 1
  K := 2
  topk := 1
  bk := 1
  posTopk := by decide
  posBk := by decide

/-- Identity routing tables for `M` slots with `BM = 1` (`tiledM = id`, `sortedIds = id`, `expertIds = 0`). -/
def idRouting (M : Nat) : RoutingTables M 1 M M (fun pm => (pm : Int)) (fun o => (o : Int))
    (fun _ => 0) (fun _ => 0) where
  pad_le := le_rfl
  tiled_nonneg := fun pm _ => Int.natCast_nonneg pm
  expert_nonneg := fun _ _ => le_rfl
  expert := fun _ _ _ _ _ _ _ => rfl
  cover := fun t ht => ⟨(t, 0), ⟨ht, Nat.one_pos, by simp⟩, by
    rintro ⟨p1, p2⟩ ⟨_, hp2, hval⟩
    have hp2' : p2 = 0 := by omega
    subst hp2'
    simp only [Int.toNat_natCast, Nat.mul_one, Nat.add_zero] at hval
    exact Prod.ext (Int.ofNat.inj hval) rfl⟩

/-- Identity routing tables satisfy `RoutingTableRange` for any `numExperts > 0`. -/
theorem idRouting_tableRange (M numExperts : Nat) (hM : M < 2 ^ 31) (hE : 0 < numExperts) :
    RoutingTableRange 1 M M numExperts (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0) where
  tiled_lt := fun _ hpm => Int.ofNat_lt.mpr hpm
  expert_lt := fun _ _ => Int.ofNat_lt.mpr hE
  sorted_inInt32 := fun pm hpm i hi => by
    have hi0 : i = 0 := by omega
    subst hi0
    simp only [Int.toNat_natCast, Nat.mul_one, Nat.add_zero]
    exact inInt32_ofNat (lt_trans hpm hM)

/-- **Sharp boundary-below instance (contiguous `c` attaining `2^31 - 1` exactly)**:
on `fixture` (`M = 2`), `BM = 1, BN = 4, G = 1, N = 2^30`, contiguous `c` (`scm = 2^30, scn = 1`),
`ConsumerInt32NoOverflow` holds (with exact maximum C offset `1 * 2^30 + (2^30 - 1) * 1 = 2^31 - 1`),
`HostLaunch` holds, and `consumerIndicesI32` computes exact `cPtrOffI32 = 2^31 - 1` on slot `1`,
column `2^30 - 1`. -/
theorem boundary_below_c_offset_exact :
    let out := consumerIndicesI32 fixture 1 4 1 (2 ^ 30) 1 1 1 1 1 (2 ^ 30) 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      (2 ^ 29 - 1) ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ 0
    ConsumerInt32NoOverflow fixture 1 4 1 (2 ^ 30) 1 1 1 1 1 (2 ^ 30) 1 2 1 ∧
    HostLaunch fixture 4 1 (2 ^ 30) (2 ^ 30) 1 ∧
    out.pidMI32 = 1 ∧ out.pidNI32 = (2 ^ 28 - 1 : Int) ∧
    out.offsTokenI32 = 1 ∧ out.offsCnI32 = (2 ^ 30 - 1 : Int) ∧
    out.cMaskI32 = Bool.true ∧ out.cPtrOffI32 = (2 ^ 31 - 1 : Int) ∧
    InInt32 out.cPtrOffI32 := by
  dsimp only
  have hcno : ConsumerInt32NoOverflow fixture 1 4 1 (2 ^ 30) 1 1 1 1 1 (2 ^ 30) 1 2 1 := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide
  have host : HostLaunch fixture 4 1 (2 ^ 30) (2 ^ 30) 1 :=
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  refine ⟨hcno, host, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide

/-- **Boundary Counterexample 1a (`+1` past `N = 2^30` wraps contiguous `c_ptrs` negative)**:
bumping `N` and `stride_cm` by `1` to `N = 2^30 + 1, scm = 2^30 + 1, scn = 1` (still contiguous `c`
satisfying `HostLaunch`, `COutLayout`, `RoutingTables`, and every scalar `< 2^31`) violates
`ConsumerInt32NoOverflow.c_offset_lt`; on active slot `t = 1` and in-bounds column
`offs_cn = 2^30 - 1 < N` (`c_mask = true`), `cPtrOffI32` wraps to `-2^31 < 0`, disagreeing with
the unbounded `Int` C offset `1 * (2^30 + 1) + (2^30 - 1) * 1 = 2^31`. -/
theorem overflow_c_offset_add_wraps_negative :
    let N := 2 ^ 30 + 1
    let scm := 2 ^ 30 + 1
    let pid := (2 ^ 28 + 1) + (2 ^ 28 - 1)
    let out := consumerIndicesI32 fixture 1 4 1 N 1 1 1 1 1 scm 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      pid ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ 0
    ¬ ConsumerInt32NoOverflow fixture 1 4 1 N 1 1 1 1 1 scm 1 2 1 ∧
    HostLaunch fixture 4 1 N scm 1 ∧
    out.pidMI32 = 1 ∧ out.pidNI32 = (2 ^ 28 - 1 : Int) ∧
    out.offsTokenI32 = 1 ∧ out.offsCnI32 = (2 ^ 30 - 1 : Int) ∧
    out.cMaskI32 = Bool.true ∧
    out.cPtrOffI32 = -(2 ^ 31 : Int) ∧
    out.cPtrOffI32 < 0 ∧
    out.cPtrOffI32 ≠ ((1 * scm + (2 ^ 30 - 1) * 1 : Nat) : Int) := by
  dsimp only
  have hnot : ¬ ConsumerInt32NoOverflow fixture 1 4 1 (2 ^ 30 + 1) 1 1 1 1 1 (2 ^ 30 + 1) 1 2 1 := by
    intro h
    have hlt := h.c_offset_lt
    revert hlt
    decide
  have host : HostLaunch fixture 4 1 (2 ^ 30 + 1) (2 ^ 30 + 1) 1 :=
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  refine ⟨hnot, host, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide

/-- **Boundary Counterexample 1b (`offs_token * stride_cm` wraps negative on contiguous `c`)**:
on `shapeM3` (`M = 3`), `BM = 1, BN = 4, G = 1, N = 2^30`, contiguous `c` (`scm = 2^30, scn = 1`):
`HostLaunch` (including `COutLayout`), `RoutingTables`, every scalar `< 2^31`, and every other
field of `ConsumerInt32NoOverflow` hold, while `c_offset_lt` fails. On active slot `t = 2`,
column `0` (`c_mask = true`), `offs_token * stride_cm` wraps directly to `-2^31 < 0`, so
`cPtrOffI32 = -2^31 ≠ 2^31` (unbounded `Int` C offset). -/
theorem overflow_c_row_mul_wraps_negative :
    let N := 2 ^ 30
    let scm := 2 ^ 30
    let pid := 2 * 2 ^ 28
    let out := consumerIndicesI32 shapeM3 1 4 1 N 1 1 1 1 1 scm 1 3 3
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      pid ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    ¬ ConsumerInt32NoOverflow shapeM3 1 4 1 N 1 1 1 1 1 scm 1 3 1 ∧
    HostLaunch shapeM3 4 1 N scm 1 ∧
    out.pidMI32 = 2 ∧ out.pidNI32 = 0 ∧
    out.offsTokenI32 = 2 ∧ out.offsCnI32 = 0 ∧
    out.cMaskI32 = Bool.true ∧
    out.cRowOffI32 = -(2 ^ 31 : Int) ∧
    out.cPtrOffI32 = -(2 ^ 31 : Int) ∧
    out.cPtrOffI32 < 0 ∧
    out.cPtrOffI32 ≠ ((2 * scm + 0 * 1 : Nat) : Int) := by
  dsimp only
  have hnot : ¬ ConsumerInt32NoOverflow shapeM3 1 4 1 (2 ^ 30) 1 1 1 1 1 (2 ^ 30) 1 3 1 := by
    intro h
    have hlt := h.c_offset_lt
    revert hlt
    decide
  have host : HostLaunch shapeM3 4 1 (2 ^ 30) (2 ^ 30) 1 :=
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  refine ⟨hnot, host, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide

/-- **Boundary Counterexample 2 (A-pointer K-loop increment `a_ptrs += BLOCK_SIZE_K * stride_ak` wraps negative)**:
on `shapeK2` (`M = 2, K = 2, BK = 1`, `kIters = 2`), `sam = 2^30, sak = 2^30`: every scalar and
initial A offset (`iter = 0`, `aPtrInitOffI32 = 2^30`) fit in `int32`, `HostLaunch` holds, and only
`a_offset_lt` fails; at K-loop iteration `iter = 1 < kIters`, `aPtrIterOffI32` wraps to
`-2^31 < 0 ≠ 2^31`. -/
theorem overflow_a_kstep_wraps_negative :
    let out0 := consumerIndicesI32 shapeK2 1 1 1 1 (2 ^ 30) (2 ^ 30) 1 1 1 1 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    let out1 := consumerIndicesI32 shapeK2 1 1 1 1 (2 ^ 30) (2 ^ 30) 1 1 1 1 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 1
    ¬ ConsumerInt32NoOverflow shapeK2 1 1 1 1 (2 ^ 30) (2 ^ 30) 1 1 1 1 1 2 1 ∧
    HostLaunch shapeK2 1 1 1 1 1 ∧
    out0.aPtrInitOffI32 = (2 ^ 30 : Int) ∧
    out1.aPtrIterOffI32 = -(2 ^ 31 : Int) ∧
    out1.aPtrIterOffI32 < 0 ∧
    out1.aPtrIterOffI32 ≠ ((1 * 2 ^ 30 + (1 * 1 + 0) * 2 ^ 30 : Nat) : Int) := by
  dsimp only
  have hnot : ¬ ConsumerInt32NoOverflow shapeK2 1 1 1 1 (2 ^ 30) (2 ^ 30) 1 1 1 1 1 2 1 := by
    intro h
    have hlt := h.a_offset_lt
    revert hlt
    decide
  have host : HostLaunch shapeK2 1 1 1 1 1 :=
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  refine ⟨hnot, host, ?_, ?_, ?_, ?_⟩ <;> decide

/-- **Boundary Counterexample 3 (B-pointer `offs_be * stride_be` wraps negative)**:
with `numExperts = 3`, `expertIds 1 = 2`, `sbe = 2^30`: every scalar fits in `int32` and only
`b_offset_lt` fails; on `pid = 1`, `bExpOffI32` and `bPtrInitOffI32` wrap to `-2^31 < 0 ≠ 2^31`. -/
theorem overflow_b_expert_wraps_negative :
    let expIds : Nat → Int := fun pm => if pm = 1 then 2 else 0
    let out := consumerIndicesI32 fixture 1 1 1 1 1 1 (2 ^ 30) 1 1 1 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) expIds
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    ¬ ConsumerInt32NoOverflow fixture 1 1 1 1 1 1 (2 ^ 30) 1 1 1 1 2 3 ∧
    out.offsBeI32 = 2 ∧
    out.bExpOffI32 = -(2 ^ 31 : Int) ∧
    out.bPtrInitOffI32 = -(2 ^ 31 : Int) ∧
    out.bPtrInitOffI32 < 0 ∧
    out.bPtrInitOffI32 ≠ ((2 * 2 ^ 30 + 0 * 1 + 0 * 1 : Nat) : Int) := by
  dsimp only
  have hnot : ¬ ConsumerInt32NoOverflow fixture 1 1 1 1 1 1 (2 ^ 30) 1 1 1 1 2 3 := by
    intro h
    have hlt := h.b_offset_lt
    revert hlt
    decide
  refine ⟨hnot, ?_, ?_, ?_, ?_, ?_⟩ <;> decide

/-- **Boundary Counterexample 4 (`swizzle_2d` `GROUP_SIZE_M * num_block_n` wraps negative)**:
at `N = 2, BN = 1` (`num_block_n = 2`) and `G = 2^30`: every scalar and the grid (`nbm * nbn = 4`)
fit in `int32`, while `swizzle_group_lt` fails (`G * nbn = 2^31`) and `swiz.numPidInGroup` wraps
to `-2^31 < 0 ≠ 2^31`. -/
theorem overflow_swizzle_group_wraps_negative :
    let out := consumerIndicesI32 fixture 1 1 (2 ^ 30) 2 1 1 1 1 1 2 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      0 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    ¬ ConsumerInt32NoOverflow fixture 1 1 (2 ^ 30) 2 1 1 1 1 1 2 1 2 1 ∧
    out.numBlockNI32 = 2 ∧
    out.swiz.numPidInGroup = -(2 ^ 31 : Int) ∧
    out.swiz.numPidInGroup < 0 ∧
    out.swiz.numPidInGroup ≠ ((2 ^ 30 * 2 : Nat) : Int) := by
  dsimp only
  have hnot : ¬ ConsumerInt32NoOverflow fixture 1 1 (2 ^ 30) 2 1 1 1 1 1 2 1 2 1 := by
    intro h
    have hlt := h.swizzle_group_lt
    revert hlt
    decide
  refine ⟨hnot, ?_, ?_, ?_, ?_⟩ <;> decide

#axiomsClean idRouting_tableRange
#axiomsClean boundary_below_c_offset_exact
#axiomsClean overflow_c_offset_add_wraps_negative
#axiomsClean overflow_c_row_mul_wraps_negative
#axiomsClean overflow_a_kstep_wraps_negative
#axiomsClean overflow_b_expert_wraps_negative
#axiomsClean overflow_swizzle_group_wraps_negative

/--
info: Trust assumptions used by idRouting_tableRange:
  none
-/
#guard_msgs in
#print_trust_assumptions idRouting_tableRange

/--
info: Trust assumptions used by boundary_below_c_offset_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions boundary_below_c_offset_exact

/--
info: Trust assumptions used by overflow_c_offset_add_wraps_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_c_offset_add_wraps_negative

/--
info: Trust assumptions used by overflow_c_row_mul_wraps_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_c_row_mul_wraps_negative

/--
info: Trust assumptions used by overflow_a_kstep_wraps_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_a_kstep_wraps_negative

/--
info: Trust assumptions used by overflow_b_expert_wraps_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_b_expert_wraps_negative

/--
info: Trust assumptions used by overflow_swizzle_group_wraps_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_swizzle_group_wraps_negative

end VeriTile.Bench.MoeAGGroupGemm.ConsumerInt32Bridge
