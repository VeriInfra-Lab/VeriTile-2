import bench.dist.moe.allgather_group_gemm.Proofs.SwizzleKernel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D6 Routing Kernels: `int32` Two's-Complement No-Overflow Bridge (#1944)

Sits **beside** the unchanged signed D6 rows (`Consumer.consumer_launch`, `source_launch_body`)
and the `Nat`/`Int` functional models in `Proofs/RoutingKernels.lean` and
`Proofs/SwizzleKernel.lean` (both left unmodified), closing the `int32` arithmetic gap for D6's
two routing kernels (`calc_sorted_gather_index_kernel` at `allgather_group_gemm_fixed.py:89-169`
and `threadblock_swizzle_ag_moe_kernel` at `threadblock_swizzle_ag_moe_triton.py:43-219`):

1. **Signed 32-bit two's-complement arithmetic (`wrapI32`, `InInt32`, `i32Add`/`Sub`/`Mul`/`Div`/`Mod`/`Cdiv`/`RangeSum`)**:
   - Models signed 32-bit two's-complement wrap-around in `[-2^31, 2^31 - 1]` with truncating
     division (`Int.tdiv`) and truncating remainder (`Int.tmod`), matching Triton/PTX `i32`
     semantics, and proves exact agreement with `Int32Bits.toInt` (`wrapI32_eq_int32Bits_toInt`)
     and `Int32Bits.inRange` (`inInt32_iff_inRange`).
2. **Host-domain no-overflow bound (`Int32NoOverflow`)**:
   - States five explicit host-domain inequalities (`numBlockM * tileSizeM < 2^31`,
     `M + tileSizeM < 2^31`, `tpSize * numExperts < 2^31`, `2 * tpSize ≤ 2^31`, and
     `ntilesNextPow2 < 2^31`) and proves (`all_intermediates_inInt32`) that EVERY scalar setup
     value, workspace index, per-(rank, expert) count, prefix sum, `tl.cdiv` numerator, padded
     slot count, `M_pad`, scatter offset, tile prefix sum, `bisect_right` index, `get_tile_stage`
     intermediate, `segment_to_stage` intermediate, stage histogram count, stage prefix sum, and
     swizzle output destination stays within `[-2^31, 2^31 - 1]`.
3. **Exact agreement with `int32` models & `RoutingTables` / consumer discharge**:
   - `runCalcSortedGatherIndexI32_eq` and `runThreadblockSwizzleI32_eq`: prove under
     `Int32NoOverflow` that the explicit `int32` two's-complement models
     `runCalcSortedGatherIndexI32` and `runThreadblockSwizzleI32` agree identically with
     `runCalcSortedGatherIndex` and `runThreadblockSwizzle`.
   - `routing_swizzle_i32_discharges_routingTables`: discharges D6's `RoutingTables` directly from
     the composed `int32` pipeline `runRoutingAndSwizzleI32` (`#print_trust_assumptions`: `none`).
   - `routing_swizzle_i32_to_consumer_launch` and `routing_swizzle_i32_to_consumer_barrier_launch`:
     plug the `int32` routing + swizzle models directly into signed `Consumer.consumer_launch` and
     gate-checked `Consumer.consumer_barrier_launch` (`#print_trust_assumptions`: ONLY A20
     `d6_fixed_allgather_gathered`).
4. **Non-vacuous concrete instances & sharp overflow negatives**:
   - `demo_int32_routing_discharge` and `boundary_below_int32_discharge` (`tileSizeM = 2^30 - 1`,
     `numBlockM * tileSizeM = 2^31 - 2`): satisfy `Int32NoOverflow` and discharge `RoutingTables`
     through the `int32` models.
   - `demo_int32_consumer_launch_values`: concrete witness through signed `consumerLaunch` with
     exact FP16 readback `[2, 3, 4, 10]` via `runRoutingAndSwizzleI32`.
   - Sharp overflow negatives just past the bound:
     - `overflow_mpad_wraps_and_fails_routingTables` (`tileSizeM = 2^30`, `numBlockM * tileSizeM = 2^31`
       wraps `M_pad` to `-2^31`, skipping `0xffffffff` padding and violating `RoutingTables`);
     - `overflow_scatter_offset_wraps_and_fails_routingTables` (`M = 3, E = 3, tileSizeM = 2^30`
       wraps `ntokens_pad_by_expert_acc[1]` to `-2^31`, scattering token `2` to `-2^31` and
       violating `RoutingTables.cover` even on `-1`-initialized stale memory);
     - `overflow_M_wraps_and_fails_routingTables` (`M = ntokens * topk = 2^31` wraps `M` to `-2^31`,
       masking off every lane and violating `RoutingTables` for any schedule);
     - `overflow_stage_span_wraps_negative` (`tpSize = localTpSize = 2^30 + 1` wraps
       `segment - rank + localTpSize` negative in `segmentToStageI32`);
     - `overflow_stage_prefix_sum_wraps` (stage counts `[2^30, 2^30]` wrap
       `ntilesByExpertByStageAccFromI32` to `-2^31`).

### Boundaries
This bridge connects the explicit `int32` two's-complement functional models
`runCalcSortedGatherIndexI32` and `runThreadblockSwizzleI32` to the `Nat`/`Int` functional models
in `RoutingKernels.lean` and `SwizzleKernel.lean`; the quoted-source, unquoted-phase, and
same-stream memory-handoff boundaries of those modules remain unchanged. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Int32Bridge

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle
open VeriTile.Bench.T04.Proofs.QuantFinalMemory

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## Section 1: Signed 32-bit two's-complement arithmetic -/

/-- Signed 32-bit two's-complement minimum `-2^31` (`-2147483648`). -/
def i32Min : Int := -2147483648

/-- Signed 32-bit two's-complement maximum `2^31 - 1` (`2147483647`). -/
def i32Max : Int := 2147483647

theorem i32Min_eq_pow : i32Min = -(2 ^ 31 : Int) := rfl

theorem i32Max_eq_pow : i32Max = (2 ^ 31 : Int) - 1 := rfl

/-- Predicate that a mathematical integer `x` fits in signed 32-bit two's-complement `int32`. -/
def InInt32 (x : Int) : Prop := i32Min ≤ x ∧ x ≤ i32Max

instance (x : Int) : Decidable (InInt32 x) :=
  inferInstanceAs (Decidable (i32Min ≤ x ∧ x ≤ i32Max))

theorem inInt32_iff_inRange (x : Int) : InInt32 x ↔ Int32Bits.inRange x = Bool.true := by
  unfold InInt32 i32Min i32Max Int32Bits.inRange
  simp only [decide_eq_true_eq]
  omega

theorem inInt32_ofNat {n : Nat} (hn : n < 2 ^ 31) : InInt32 (n : Int) := by
  unfold InInt32 i32Min i32Max
  omega

/-- Signed 32-bit two's-complement wrap-around into `[-2^31, 2^31 - 1]`. -/
def wrapI32 (x : Int) : Int :=
  ((x + 2147483648) % 4294967296) - 2147483648

theorem wrapI32_inInt32 (x : Int) : InInt32 (wrapI32 x) := by
  unfold InInt32 wrapI32 i32Min i32Max
  have h1 : 0 ≤ (x + 2147483648) % 4294967296 := Int.emod_nonneg _ (by decide)
  have h2 : (x + 2147483648) % 4294967296 < 4294967296 := Int.emod_lt_of_pos _ (by decide)
  omega

theorem wrapI32_eq_self {x : Int} (hx : InInt32 x) : wrapI32 x = x := by
  unfold InInt32 i32Min i32Max at hx
  unfold wrapI32
  have hlo : 0 ≤ x + 2147483648 := by omega
  have hhi : x + 2147483648 < 4294967296 := by omega
  rw [Int.emod_eq_of_lt hlo hhi]
  omega

theorem wrapI32_ofNat {n : Nat} (hn : n < 2 ^ 31) : wrapI32 (n : Int) = (n : Int) :=
  wrapI32_eq_self (inInt32_ofNat hn)

theorem wrapI32_eq_int32Bits_toInt (x : Int) :
    wrapI32 x = Int32Bits.toInt { bits := BitVec.ofInt 32 x } := by
  unfold wrapI32 Int32Bits.toInt
  have htoNat : (BitVec.ofInt 32 x).toNat = (x % 4294967296).toNat := by
    simp [BitVec.toNat_ofInt]
  rw [htoNat]
  set r := x % 4294967296 with hr_def
  have hr_lo : 0 ≤ r := Int.emod_nonneg x (by decide)
  have hr_hi : r < 4294967296 := Int.emod_lt_of_pos x (by decide)
  have hr_toNat : Int.ofNat r.toNat = r := Int.toNat_of_nonneg hr_lo
  have hmod : (x + 2147483648) % 4294967296 = (r + 2147483648) % 4294967296 := by
    rw [Int.add_emod, ← hr_def, Int.emod_eq_of_lt (by decide : (0 : Int) ≤ 2147483648) (by decide)]
  rw [hmod]
  by_cases hlt : r.toNat < 2 ^ 31
  · rw [if_pos hlt]
    have hr_lt : r < 2147483648 := by omega
    rw [Int.emod_eq_of_lt (by omega) (by omega), hr_toNat]
    omega
  · rw [if_neg hlt]
    have hr_ge : 2147483648 ≤ r := by omega
    have hshift : (r + 2147483648) % 4294967296 = r - 2147483648 := by
      have hsub : r + 2147483648 = (r - 2147483648) + 4294967296 := by omega
      rw [hsub, Int.add_emod_right, Int.emod_eq_of_lt (by omega) (by omega)]
    have h232 : Int.ofNat (2 ^ 32) = 4294967296 := rfl
    rw [hshift, hr_toNat, h232]
    omega

/-- Signed 32-bit wrapping addition. -/
def i32Add (a b : Int) : Int := wrapI32 (a + b)

/-- Signed 32-bit wrapping subtraction. -/
def i32Sub (a b : Int) : Int := wrapI32 (a - b)

/-- Signed 32-bit wrapping multiplication. -/
def i32Mul (a b : Int) : Int := wrapI32 (a * b)

/-- Signed 32-bit truncating division (`div.s32` / `Op.truncDiv`). -/
def i32Div (a b : Int) : Int := wrapI32 (Int.tdiv a b)

/-- Signed 32-bit truncating remainder (`rem.s32` / `Op.truncMod`). -/
def i32Mod (a b : Int) : Int := wrapI32 (Int.tmod a b)

/-- Signed 32-bit `tl.cdiv(a, b) = ((a + b) - 1) // b` (matching Triton left-to-right `a + b - 1`). -/
def i32Cdiv (a b : Int) : Int := i32Div (i32Sub (i32Add a b) 1) b

/-- Signed 32-bit left-to-right range summation (models `tl.sum` / `tl.cumsum` in `i32`). -/
def i32RangeSum (f : Nat → Int) (n : Nat) : Int :=
  (List.range n).foldl (fun acc i => i32Add acc (f i)) 0

/-- The `0xffffffff` padding sentinel in signed 32-bit two's-complement (`-1`). -/
def padSentinelI32 : Int := wrapI32 0xffffffff

theorem padSentinelI32_eq : padSentinelI32 = padSentinel := by
  rw [padSentinel_eq_negOne]
  decide

theorem i32Add_eq {a b : Int} (h : InInt32 (a + b)) : i32Add a b = a + b :=
  wrapI32_eq_self h

theorem i32Sub_eq {a b : Int} (h : InInt32 (a - b)) : i32Sub a b = a - b :=
  wrapI32_eq_self h

theorem i32Mul_eq {a b : Int} (h : InInt32 (a * b)) : i32Mul a b = a * b :=
  wrapI32_eq_self h

theorem i32Div_ofNat {a b : Nat} (ha : a < 2 ^ 31) :
    i32Div (a : Int) (b : Int) = ((a / b : Nat) : Int) := by
  unfold i32Div
  rw [← Int.ofNat_tdiv]
  exact wrapI32_ofNat (lt_of_le_of_lt (Nat.div_le_self a b) ha)

theorem i32Mod_ofNat {a b : Nat} (ha : a < 2 ^ 31) :
    i32Mod (a : Int) (b : Int) = ((a % b : Nat) : Int) := by
  unfold i32Mod
  rw [← Int.ofNat_tmod]
  exact wrapI32_ofNat (lt_of_le_of_lt (Nat.mod_le a b) ha)

theorem i32Mod_eq {a : Int} {b : Nat} (hb : 0 < b) (hb31 : b < 2 ^ 31) :
    i32Mod a (b : Int) = Int.tmod a (b : Int) := by
  unfold i32Mod
  have hnat : (Int.tmod a (b : Int)).natAbs < b := by
    have h1 : (Int.tmod a (b : Int)).natAbs = a.natAbs % b := by simp [Int.natAbs_tmod]
    rw [h1]
    exact Nat.mod_lt _ hb
  exact wrapI32_eq_self (by unfold InInt32 i32Min i32Max; omega)

theorem i32Cdiv_ofNat {a b : Nat} (hb : 0 < b) (hab : a + b < 2 ^ 31) :
    i32Cdiv (a : Int) (b : Int) = ((Routing.cdiv a b : Nat) : Int) := by
  unfold i32Cdiv Routing.cdiv
  have h1 : i32Add (a : Int) (b : Int) = ((a + b : Nat) : Int) := by
    rw [i32Add_eq]
    · exact_mod_cast rfl
    · unfold InInt32 i32Min i32Max; omega
  have h2 : i32Sub ((a + b : Nat) : Int) 1 = ((a + b - 1 : Nat) : Int) := by
    rw [i32Sub_eq]
    · omega
    · unfold InInt32 i32Min i32Max; omega
  rw [h1, h2]
  exact i32Div_ofNat (by omega)

theorem i32RangeSum_zero (f : Nat → Int) : i32RangeSum f 0 = 0 := rfl

theorem i32RangeSum_succ (f : Nat → Int) (n : Nat) :
    i32RangeSum f (n + 1) = i32Add (i32RangeSum f n) (f n) := by
  unfold i32RangeSum
  rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

/-- Under a total sum `< 2^31`, EVERY partial sum of `i32RangeSum` fits in `int32` and equals the
exact `Nat` sum. -/
theorem i32RangeSum_eq_nat (f : Nat → Int) (g : Nat → Nat) (n : Nat)
    (hfg : ∀ i < n, f i = (g i : Int))
    (hsum : ∑ i ∈ Finset.range n, g i < 2 ^ 31) :
    (∀ k ≤ n, InInt32 ((∑ i ∈ Finset.range k, g i : Nat) : Int)) ∧
    i32RangeSum f n = ((∑ i ∈ Finset.range n, g i : Nat) : Int) := by
  have hprefix : ∀ k ≤ n,
      InInt32 ((∑ i ∈ Finset.range k, g i : Nat) : Int) ∧
      i32RangeSum f k = ((∑ i ∈ Finset.range k, g i : Nat) : Int) := by
    intro k
    induction k with
    | zero =>
      intro _
      refine ⟨inInt32_ofNat (by simp), rfl⟩
    | succ m ih =>
      intro hm
      have hle_m : m ≤ n := Nat.le_of_succ_le hm
      obtain ⟨_, hprev⟩ := ih hle_m
      have hsum_succ : ∑ i ∈ Finset.range (m + 1), g i < 2 ^ 31 :=
        lt_of_le_of_lt (Finset.sum_le_sum_of_subset (Finset.range_mono hm)) hsum
      have hin : InInt32 ((∑ i ∈ Finset.range (m + 1), g i : Nat) : Int) :=
        inInt32_ofNat hsum_succ
      refine ⟨hin, ?_⟩
      rw [i32RangeSum_succ, hprev, hfg m (Nat.lt_of_succ_le hm), Finset.sum_range_succ]
      rw [i32Add_eq]
      · exact_mod_cast rfl
      · rw [Finset.sum_range_succ] at hin
        exact_mod_cast hin
  exact ⟨fun k hk => (hprefix k hk).1, (hprefix n (Nat.le_refl n)).2⟩

/-! ## Section 2: Host-domain no-overflow bound (`Int32NoOverflow`) -/

/-- **Host-domain no-overflow bound** for D6's two routing kernels
(`calc_sorted_gather_index_kernel` and `threadblock_swizzle_ag_moe_kernel`).
Under these five host-checkable inequalities on `(cfg, localTpSize, ntilesNextPow2)`, every
intermediate arithmetic value in both kernels stays within signed 32-bit two's-complement
`[-2^31, 2^31 - 1]`. -/
structure Int32NoOverflow (cfg : RoutingConfig) (localTpSize ntilesNextPow2 : Nat) : Prop where
  /-- Worst-case padded slot count `numBlockM * BLOCK_SIZE_M < 2^31`. -/
  padded_slots_lt : cfg.numBlockM * cfg.tileSizeM < 2 ^ 31
  /-- Ceiling-division numerator bound `M + BLOCK_SIZE_M < 2^31`. -/
  cdiv_arg_lt : cfg.M + cfg.tileSizeM < 2 ^ 31
  /-- 2D workspace index bound `TP_SIZE * NUM_EXPERTS < 2^31`. -/
  workspace_lt : cfg.tpSize * cfg.numExperts < 2 ^ 31
  /-- Stage-mapping span bound `2 * TP_SIZE ≤ 2^31` (for `segment - rank + LOCAL_TP_SIZE` and
  `snode - node + NNODES`). -/
  tpSize_half_le : 2 * cfg.tpSize ≤ 2 ^ 31
  /-- Swizzle vector width `NTILES_NEXT_POW_OF_2 < 2^31`. -/
  ntilesPow2_lt : ntilesNextPow2 < 2 ^ 31

namespace Int32NoOverflow

theorem M_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) : cfg.M < 2 ^ 31 := by
  have := cfg.posTile
  have := h.cdiv_arg_lt
  omega

theorem tileSizeM_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) : cfg.tileSizeM < 2 ^ 31 := by
  have := h.cdiv_arg_lt
  omega

theorem ntokens_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) : cfg.ntokens < 2 ^ 31 := by
  have hle : cfg.ntokens ≤ cfg.M := by
    unfold RoutingConfig.ntokens RoutingConfig.M
    simpa [Nat.mul_one] using Nat.mul_le_mul_left (cfg.tpSize * cfg.rows) cfg.posTopk
  exact lt_of_le_of_lt hle h.M_lt

theorem mPerRank_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) : cfg.mPerRank < 2 ^ 31 := by
  have hle : cfg.mPerRank ≤ cfg.M := by
    rw [cfg.M_eq_tp_mul_mPerRank]
    simpa [Nat.one_mul] using Nat.mul_le_mul_right cfg.mPerRank cfg.posTp
  exact lt_of_le_of_lt hle h.M_lt

theorem rows_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) : cfg.rows < 2 ^ 31 := by
  have hle : cfg.rows ≤ cfg.mPerRank := by
    unfold RoutingConfig.mPerRank
    simpa [Nat.mul_one] using Nat.mul_le_mul_left cfg.rows cfg.posTopk
  exact lt_of_le_of_lt hle h.mPerRank_lt

theorem topk_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) : cfg.topk < 2 ^ 31 := by
  have hle : cfg.topk ≤ cfg.mPerRank := by
    unfold RoutingConfig.mPerRank
    simpa [Nat.one_mul] using Nat.mul_le_mul_right cfg.topk cfg.posRows
  exact lt_of_le_of_lt hle h.mPerRank_lt

theorem tpSize_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) : cfg.tpSize < 2 ^ 31 := by
  have := h.tpSize_half_le
  omega

theorem numBlockM_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) : cfg.numBlockM < 2 ^ 31 := by
  have hle : cfg.numBlockM ≤ cfg.numBlockM * cfg.tileSizeM := by
    simpa [Nat.mul_one] using Nat.mul_le_mul_left cfg.numBlockM cfg.posTile
  exact lt_of_le_of_lt hle h.padded_slots_lt

theorem numExperts_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) : cfg.numExperts < 2 ^ 31 := by
  have hle : cfg.numExperts ≤ cfg.tpSize * cfg.numExperts := by
    simpa [Nat.one_mul] using Nat.mul_le_mul_right cfg.numExperts cfg.posTp
  exact lt_of_le_of_lt hle h.workspace_lt

theorem ntilesPad_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    {topkIds : Nat → Nat} (hvalid : ValidTopkIds cfg topkIds) :
    ntilesPad cfg topkIds < 2 ^ 31 :=
  lt_of_le_of_lt (ntilesPad_le_numBlockM cfg topkIds hvalid) h.numBlockM_lt

theorem mPad_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    {topkIds : Nat → Nat} (hvalid : ValidTopkIds cfg topkIds) :
    mPad cfg topkIds < 2 ^ 31 := by
  rw [mPad_eq]
  have hle := Nat.mul_le_mul_right cfg.tileSizeM (ntilesPad_le_numBlockM cfg topkIds hvalid)
  exact lt_of_le_of_lt hle h.padded_slots_lt

theorem countExpert_le_M {cfg : RoutingConfig} (topkIds : Nat → Nat) (e : Nat) :
    countExpert cfg topkIds e ≤ cfg.M := by
  unfold countExpert
  calc ((Finset.univ : Finset (Fin cfg.M)).filter (fun t => topkIds t.val = e)).card
      ≤ (Finset.univ : Finset (Fin cfg.M)).card := Finset.card_le_card (Finset.filter_subset _ _)
    _ = cfg.M := by simp

theorem countBucket_le_countExpert {cfg : RoutingConfig} (topkIds : Nat → Nat) (r e : Nat) :
    countBucket cfg topkIds r e ≤ countExpert cfg topkIds e := by
  unfold countBucket countExpert
  apply Finset.card_le_card
  intro t ht
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht ⊢
  exact ht.2

theorem countBucket_le_M {cfg : RoutingConfig} (topkIds : Nat → Nat) (r e : Nat) :
    countBucket cfg topkIds r e ≤ cfg.M :=
  le_trans (countBucket_le_countExpert topkIds r e) (countExpert_le_M topkIds e)

theorem countExpert_add_tile_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2) (topkIds : Nat → Nat) (e : Nat) :
    countExpert cfg topkIds e + cfg.tileSizeM < 2 ^ 31 := by
  have := countExpert_le_M (cfg := cfg) topkIds e
  have := h.cdiv_arg_lt
  omega

theorem localTpSize_le_tpSize {cfg : RoutingConfig} {localTpSize : Nat}
    (hdvd : localTpSize ∣ cfg.tpSize) : localTpSize ≤ cfg.tpSize :=
  Nat.le_of_dvd cfg.posTp hdvd

theorem localTpSize_lt {cfg : RoutingConfig} {localTpSize ntilesNextPow2 : Nat}
    (h : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hdvd : localTpSize ∣ cfg.tpSize) : localTpSize < 2 ^ 31 :=
  lt_of_le_of_lt (localTpSize_le_tpSize hdvd) h.tpSize_lt

end Int32NoOverflow

/-- **Intermediate-value no-overflow certificate**: under `Int32NoOverflow`, every intermediate
scalar, workspace offset, histogram count, prefix sum, `tl.cdiv` numerator, padded slot count,
`M_pad`, scatter offset, tile prefix sum, `get_tile_stage` coordinate, `segment_to_stage` term,
and stage prefix sum in both routing kernels lies in `[-2^31, 2^31 - 1]`. -/
theorem all_intermediates_inInt32 (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (rank localTpSize ntilesNextPow2 : Nat)
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hvalid : ValidTopkIds cfg topkIds)
    (hrank : rank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize) :
    -- Scalar setup
    (InInt32 cfg.ntokens ∧ InInt32 cfg.rows ∧ InInt32 cfg.mPerRank ∧ InInt32 cfg.M ∧
      InInt32 cfg.tpSize ∧ InInt32 cfg.numExperts ∧ InInt32 cfg.tileSizeM ∧
      InInt32 cfg.numBlockM ∧ InInt32 localTpSize ∧ InInt32 ntilesNextPow2) ∧
    -- 2D workspace offsets
    (∀ r < cfg.tpSize, ∀ e < cfg.numExperts,
      InInt32 ((r * cfg.numExperts + e : Nat) : Int) ∧
      InInt32 ((e * cfg.tpSize + r : Nat) : Int)) ∧
    -- Part 1 counts, prefix sums, cdiv numerators, padded counts, M_pad, and scatter destinations
    (∀ e < cfg.numExperts,
      InInt32 (countExpert cfg topkIds e) ∧
      InInt32 ((countExpert cfg topkIds e + cfg.tileSizeM : Nat) : Int) ∧
      InInt32 (padTilesExpert cfg topkIds e) ∧
      InInt32 (padCountExpert cfg topkIds e) ∧
      InInt32 (ntokensPadByExpertAcc cfg topkIds e) ∧
      (∀ r < cfg.tpSize,
        InInt32 (countBucket cfg topkIds r e) ∧
        InInt32 (ntokensByExpertByRankAcc cfg topkIds e r) ∧
        (∀ k < countBucket cfg topkIds r e,
          InInt32 ((expertPadStart cfg topkIds e + rankStart cfg topkIds e r : Nat) : Int) ∧
          InInt32 ((expertPadStart cfg topkIds e + rankStart cfg topkIds e r + k : Nat) : Int)))) ∧
    InInt32 (ntilesPad cfg topkIds) ∧ InInt32 (mPad cfg topkIds) ∧
    -- Part 2 tile prefix sums, get_tile_stage coordinates, and segment_to_stage intermediates
    (∀ e < cfg.numExperts, InInt32 (expertTileStart cfg topkIds (e + 1))) ∧
    (∀ e < cfg.numExperts, ∀ tm < padTilesExpert cfg topkIds e,
      InInt32 ((tm * cfg.tileSizeM : Nat) : Int) ∧
      InInt32 ((tm * cfg.tileSizeM + cfg.tileSizeM : Nat) : Int)) ∧
    (∀ seg < cfg.tpSize,
      let nnodes := cfg.tpSize / localTpSize
      let snode := seg / localTpSize
      let node := rank / localTpSize
      InInt32 ((snode : Int) - (node : Int)) ∧
      InInt32 ((snode : Int) - (node : Int) + (nnodes : Int)) ∧
      InInt32 ((seg : Int) - (rank : Int)) ∧
      InInt32 ((seg : Int) - (rank : Int) + (localTpSize : Int)) ∧
      InInt32 (segmentToStageInt seg rank cfg.tpSize localTpSize)) := by
  refine ⟨⟨inInt32_ofNat hno.ntokens_lt, inInt32_ofNat hno.rows_lt,
      inInt32_ofNat hno.mPerRank_lt, inInt32_ofNat hno.M_lt,
      inInt32_ofNat hno.tpSize_lt, inInt32_ofNat hno.numExperts_lt,
      inInt32_ofNat hno.tileSizeM_lt, inInt32_ofNat hno.numBlockM_lt,
      inInt32_ofNat (hno.localTpSize_lt hdvd), inInt32_ofNat hno.ntilesPow2_lt⟩,
    ?_, ?_, inInt32_ofNat (hno.ntilesPad_lt hvalid), inInt32_ofNat (hno.mPad_lt hvalid),
    ?_, ?_, ?_⟩
  · intro r hr e he
    have h1 : r * cfg.numExperts + e < cfg.tpSize * cfg.numExperts := by
      have : (r + 1) * cfg.numExperts ≤ cfg.tpSize * cfg.numExperts :=
        Nat.mul_le_mul_right cfg.numExperts hr
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
    have h2 : e * cfg.tpSize + r < cfg.tpSize * cfg.numExperts := by
      have : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
        Nat.mul_le_mul_right cfg.tpSize he
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm cfg.numExperts cfg.tpSize] at this
      omega
    exact ⟨inInt32_ofNat (lt_of_lt_of_le h1 (Nat.le_of_lt hno.workspace_lt)),
      inInt32_ofNat (lt_of_lt_of_le h2 (Nat.le_of_lt hno.workspace_lt))⟩
  · intro e he
    have hpadAcc_le : ntokensPadByExpertAcc cfg topkIds e ≤ mPad cfg topkIds := by
      unfold ntokensPadByExpertAcc mPad
      exact Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_of_lt he))
    have hpadCnt_le : padCountExpert cfg topkIds e ≤ mPad cfg topkIds := by
      have h1 : padCountExpert cfg topkIds e ≤ ntokensPadByExpertAcc cfg topkIds e := by
        unfold ntokensPadByExpertAcc
        rw [Finset.sum_range_succ]
        omega
      exact le_trans h1 hpadAcc_le
    have hpadTiles_le : padTilesExpert cfg topkIds e ≤ ntilesPad cfg topkIds := by
      unfold ntilesPad
      exact Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr he)
    refine ⟨inInt32_ofNat (lt_of_le_of_lt (Int32NoOverflow.countExpert_le_M topkIds e) hno.M_lt),
      inInt32_ofNat (hno.countExpert_add_tile_lt topkIds e),
      inInt32_ofNat (lt_of_le_of_lt hpadTiles_le (hno.ntilesPad_lt hvalid)),
      inInt32_ofNat (lt_of_le_of_lt hpadCnt_le (hno.mPad_lt hvalid)),
      inInt32_ofNat (lt_of_le_of_lt hpadAcc_le (hno.mPad_lt hvalid)), ?_⟩
    intro r hr
    have hacc_le : ntokensByExpertByRankAcc cfg topkIds e r ≤ countExpert cfg topkIds e := by
      rw [← sum_countBucket_eq_countExpert cfg topkIds e]
      unfold ntokensByExpertByRankAcc
      exact Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_of_lt hr))
    refine ⟨inInt32_ofNat (lt_of_le_of_lt (Int32NoOverflow.countBucket_le_M topkIds r e) hno.M_lt),
      inInt32_ofNat (lt_of_le_of_lt (le_trans hacc_le (Int32NoOverflow.countExpert_le_M topkIds e)) hno.M_lt), ?_⟩
    intro k hk
    have h1 := rankStart_add_count_le cfg topkIds e hr
    have h2 := countExpert_le_padCountExpert cfg topkIds e
    have h3 : expertPadStart cfg topkIds (e + 1) ≤ mPad cfg topkIds :=
      expertPadStart_mono cfg topkIds (Nat.succ_le_of_lt he)
    rw [expertPadStart_succ] at h3
    have hm := hno.mPad_lt hvalid
    exact ⟨inInt32_ofNat (by omega), inInt32_ofNat (by omega)⟩
  · intro e he
    have hle : expertTileStart cfg topkIds (e + 1) ≤ ntilesPad cfg topkIds :=
      expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt he)
    exact inInt32_ofNat (lt_of_le_of_lt hle (hno.ntilesPad_lt hvalid))
  · intro e he tm htm
    have hmul : (tm + 1) * cfg.tileSizeM ≤ padCountExpert cfg topkIds e := by
      unfold padCountExpert
      exact Nat.mul_le_mul_right cfg.tileSizeM htm
    have hpadCnt_le : padCountExpert cfg topkIds e ≤ mPad cfg topkIds := by
      unfold mPad
      exact Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr he)
    rw [Nat.add_mul, Nat.one_mul] at hmul
    have hm := hno.mPad_lt hvalid
    exact ⟨inInt32_ofNat (by omega), inInt32_ofNat (by omega)⟩
  · intro seg hseg
    dsimp only
    set nnodes := cfg.tpSize / localTpSize
    set snode := seg / localTpSize
    set node := rank / localTpSize
    have hnn_le : nnodes ≤ cfg.tpSize := Nat.div_le_self _ _
    have hsnode_lt : snode < nnodes := by
      rw [Nat.div_lt_iff_lt_mul hposL, Nat.div_mul_cancel hdvd]; exact hseg
    have hnode_lt : node < nnodes := by
      rw [Nat.div_lt_iff_lt_mul hposL, Nat.div_mul_cancel hdvd]; exact hrank
    have hloc_le : localTpSize ≤ cfg.tpSize := Nat.le_of_dvd cfg.posTp hdvd
    have hhalf := hno.tpSize_half_le
    have hst := segmentToStageInt_bounds seg rank cfg.tpSize localTpSize hposL hdvd hseg hrank
    have hs0 : (0 : Int) ≤ (snode : Int) := Int.natCast_nonneg snode
    have hn0 : (0 : Int) ≤ (node : Int) := Int.natCast_nonneg node
    have hnn0 : (0 : Int) ≤ (nnodes : Int) := Int.natCast_nonneg nnodes
    refine ⟨by unfold InInt32 i32Min i32Max; omega,
      by unfold InInt32 i32Min i32Max; omega,
      by unfold InInt32 i32Min i32Max; omega,
      by unfold InInt32 i32Min i32Max; omega,
      by unfold InInt32 i32Min i32Max; omega⟩

#axiomsClean all_intermediates_inInt32

/--
info: Trust assumptions used by all_intermediates_inInt32:
  none
-/
#guard_msgs in
#print_trust_assumptions all_intermediates_inInt32

/-! ## Section 3: Explicit `int32` model of `calc_sorted_gather_index_kernel` -/

/-- Per-(rank, expert) `int32` histogram table (`ntokens_by_rank_by_expert`). -/
abbrev HistI32 := Nat → Nat → Int

/-- One relaxed `atomic_add(..., 1)` step in Phase 2 using signed 32-bit two's-complement
arithmetic (`allgather_group_gemm_fixed.py:123-128`), including `mask = off < M`. -/
def histStepI32 (cfg : RoutingConfig) (topkIds : Nat → Nat) (mI32 mPerRankI32 : Int)
    (counter : HistI32) (t : Fin cfg.M) : HistI32 :=
  let off := wrapI32 (t.val : Int)
  if off < mI32 then
    let eI32 := wrapI32 (topkIds t.val : Int)
    let rI32 := i32Div off mPerRankI32
    fun r e => if (r : Int) = rI32 ∧ (e : Int) = eI32 then i32Add (counter r e) 1 else counter r e
  else
    counter

/-- Phase 1 + Phase 2 in `int32` (`allgather_group_gemm_fixed.py:105-129`). -/
def runHistPhaseI32 (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (schedHist : List (Fin cfg.M)) : HistI32 :=
  let ntokensI32 := i32Mul (wrapI32 (cfg.tpSize : Int)) (wrapI32 (cfg.rows : Int))
  let ntokensPerRankI32 := i32Div ntokensI32 (wrapI32 (cfg.tpSize : Int))
  let mPerRankI32 := i32Mul ntokensPerRankI32 (wrapI32 (cfg.topk : Int))
  let mI32 := i32Mul ntokensI32 (wrapI32 (cfg.topk : Int))
  schedHist.foldl (histStepI32 cfg topkIds mI32 mPerRankI32) (fun _ _ => 0)

/-- Phase 3 transpose in `int32` (`ntokens_by_rank_by_expert.T`, L133). -/
def histTransposeI32 (hist : HistI32) (e r : Nat) : Int := hist r e

/-- Phase 3 per-expert count in `int32` (`tl.sum(..., axis=1)`, L136). -/
def ntokensByExpertFromI32 (cfg : RoutingConfig) (hist : HistI32) (e : Nat) : Int :=
  i32RangeSum (fun r => histTransposeI32 hist e r) cfg.tpSize

/-- Phase 3 per-expert padded slot count in `int32` (`tl.cdiv(..., TILE_SIZE_M) * TILE_SIZE_M`, L137). -/
def ntokensPadByExpertFromI32 (cfg : RoutingConfig) (hist : HistI32) (e : Nat) : Int :=
  i32Mul (i32Cdiv (ntokensByExpertFromI32 cfg hist e) (wrapI32 (cfg.tileSizeM : Int)))
    (wrapI32 (cfg.tileSizeM : Int))

/-- Phase 3 inclusive expert padded prefix sum in `int32` (`tl.cumsum(..., axis=0)`, L138). -/
def ntokensPadByExpertAccFromI32 (cfg : RoutingConfig) (hist : HistI32) (e : Nat) : Int :=
  i32RangeSum (fun e' => ntokensPadByExpertFromI32 cfg hist e') (e + 1)

/-- Phase 3 inclusive rank-within-expert prefix sum in `int32` (`tl.cumsum(..., axis=1)`, L135). -/
def ntokensByExpertByRankAccFromI32 (hist : HistI32) (e r : Nat) : Int :=
  i32RangeSum (fun r' => histTransposeI32 hist e r') (r + 1)

/-- Phase 3 total padded slots `M_pad` in `int32` (`tl.sum(ntokens_pad_by_expert)`, L139). -/
def mPadFromI32 (cfg : RoutingConfig) (hist : HistI32) : Int :=
  i32RangeSum (fun e => ntokensPadByExpertFromI32 cfg hist e) cfg.numExperts

/-- Phase 4 `0xffffffff` padding fill in `int32` (`allgather_group_gemm_fixed.py:148-151`):
writes `padSentinelI32` (`-1`) whenever `(o : Int) < mPadI32`. If `mPadI32` wrapped negative,
zero lanes satisfy `o < mPadI32` and `stale` is left untouched. -/
def padInitBufferI32 (mPadI32 : Int) (stale : Nat → Int) : Nat → Int :=
  fun o => if (o : Int) < mPadI32 then padSentinelI32 else stale o

/-- Phase 5 scatter step in `int32` (`allgather_group_gemm_fixed.py:153-169`). -/
def scatterStepI32 (cfg : RoutingConfig) (topkIds : Nat → Nat) (mI32 mPerRankI32 : Int)
    (padByExpertAcc : Nat → Int) (byExpertByRankAcc : Nat → Nat → Int)
    (st : HistI32 × (Nat → Int)) (t : Fin cfg.M) : HistI32 × (Nat → Int) :=
  let off := wrapI32 (t.val : Int)
  if off < mI32 then
    let eI32 := wrapI32 (topkIds t.val : Int)
    let rI32 := i32Div off mPerRankI32
    let offByExpertPad := if eI32 = 0 then 0 else padByExpertAcc (i32Sub eI32 1).toNat
    let offInExpertByRank := if rI32 = 0 then 0 else byExpertByRankAcc eI32.toNat (i32Sub rI32 1).toNat
    let tokIdx := st.1 rI32.toNat eI32.toNat
    let dst := i32Add (i32Add offByExpertPad offInExpertByRank) tokIdx
    (histStepI32 cfg topkIds mI32 mPerRankI32 st.1 t,
     fun o => if (o : Int) = dst then off else st.2 o)
  else
    st

/-- Phase 5 scatter loop in `int32`. -/
def runScatterPhaseI32 (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (padByExpertAcc : Nat → Int) (byExpertByRankAcc : Nat → Nat → Int)
    (init : Nat → Int) (schedScatter : List (Fin cfg.M)) : HistI32 × (Nat → Int) :=
  let ntokensI32 := i32Mul (wrapI32 (cfg.tpSize : Int)) (wrapI32 (cfg.rows : Int))
  let ntokensPerRankI32 := i32Div ntokensI32 (wrapI32 (cfg.tpSize : Int))
  let mPerRankI32 := i32Mul ntokensPerRankI32 (wrapI32 (cfg.topk : Int))
  let mI32 := i32Mul ntokensI32 (wrapI32 (cfg.topk : Int))
  schedScatter.foldl
    (scatterStepI32 cfg topkIds mI32 mPerRankI32 padByExpertAcc byExpertByRankAcc)
    (fun _ _ => 0, init)

/-- Complete 5-phase `int32` two's-complement model of `calc_sorted_gather_index_kernel`. -/
def runCalcSortedGatherIndexI32 (cfg : RoutingConfig) (topkIds : Nat → Nat) (stale : Nat → Int)
    (schedHist schedScatter : List (Fin cfg.M)) : HistI32 × Int × (Nat → Int) :=
  let hist := runHistPhaseI32 cfg topkIds schedHist
  let padAcc := ntokensPadByExpertAccFromI32 cfg hist
  let rankAcc := ntokensByExpertByRankAccFromI32 hist
  let mp := mPadFromI32 cfg hist
  let init := padInitBufferI32 mp stale
  let (cnt, sorted) := runScatterPhaseI32 cfg topkIds padAcc rankAcc init schedScatter
  (cnt, mp, sorted)

private theorem setup_scalars_i32_eq (cfg : RoutingConfig) {localTpSize ntilesNextPow2 : Nat}
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2) :
    let ntokensI32 := i32Mul (wrapI32 (cfg.tpSize : Int)) (wrapI32 (cfg.rows : Int))
    let ntokensPerRankI32 := i32Div ntokensI32 (wrapI32 (cfg.tpSize : Int))
    let mPerRankI32 := i32Mul ntokensPerRankI32 (wrapI32 (cfg.topk : Int))
    let mI32 := i32Mul ntokensI32 (wrapI32 (cfg.topk : Int))
    ntokensI32 = (cfg.ntokens : Int) ∧
    ntokensPerRankI32 = (cfg.rows : Int) ∧
    mPerRankI32 = (cfg.mPerRank : Int) ∧
    mI32 = (cfg.M : Int) := by
  dsimp only
  have hnt : i32Mul (wrapI32 (cfg.tpSize : Int)) (wrapI32 (cfg.rows : Int)) = (cfg.ntokens : Int) := by
    rw [wrapI32_ofNat hno.tpSize_lt, wrapI32_ofNat hno.rows_lt, i32Mul_eq]
    · unfold RoutingConfig.ntokens; exact_mod_cast rfl
    · have := hno.ntokens_lt; unfold RoutingConfig.ntokens at this
      unfold InInt32 i32Min i32Max; omega
  have hnr : i32Div (cfg.ntokens : Int) (wrapI32 (cfg.tpSize : Int)) = (cfg.rows : Int) := by
    rw [wrapI32_ofNat hno.tpSize_lt, i32Div_ofNat hno.ntokens_lt]
    unfold RoutingConfig.ntokens
    rw [Nat.mul_div_cancel_left cfg.rows cfg.posTp]
  have hmpr : i32Mul (cfg.rows : Int) (wrapI32 (cfg.topk : Int)) = (cfg.mPerRank : Int) := by
    rw [wrapI32_ofNat hno.topk_lt, i32Mul_eq]
    · unfold RoutingConfig.mPerRank; exact_mod_cast rfl
    · have := hno.mPerRank_lt; unfold RoutingConfig.mPerRank at this
      unfold InInt32 i32Min i32Max; omega
  have hm : i32Mul (cfg.ntokens : Int) (wrapI32 (cfg.topk : Int)) = (cfg.M : Int) := by
    rw [wrapI32_ofNat hno.topk_lt, i32Mul_eq]
    · unfold RoutingConfig.ntokens RoutingConfig.M; exact_mod_cast rfl
    · have := hno.M_lt; unfold RoutingConfig.ntokens RoutingConfig.M at *;
      unfold InInt32 i32Min i32Max; omega
  rw [hnt, hnr, hmpr, hm]
  exact ⟨rfl, rfl, rfl, rfl⟩

private theorem histStepI32_eq_of_lt (cfg : RoutingConfig) (topkIds : Nat → Nat)
    {localTpSize ntilesNextPow2 : Nat}
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hvalid : ValidTopkIds cfg topkIds)
    (cntN : Hist) (cntI : HistI32) (t : Fin cfg.M)
    (hagree : ∀ r e, cntI r e = (cntN r e : Int))
    (hbnd : cntN (cfg.rankOf t.val) (topkIds t.val) + 1 < 2 ^ 31) :
    ∀ r e, histStepI32 cfg topkIds (cfg.M : Int) (cfg.mPerRank : Int) cntI t r e =
      (histStep cfg topkIds cntN t r e : Int) := by
  intro r e
  unfold histStepI32 histStep
  have ht_lt : t.val < 2 ^ 31 := lt_trans t.isLt hno.M_lt
  have he_lt : topkIds t.val < 2 ^ 31 := lt_trans (hvalid t.val t.isLt) hno.numExperts_lt
  rw [wrapI32_ofNat ht_lt, if_pos (Int.ofNat_lt.mpr t.isLt),
    wrapI32_ofNat he_lt, i32Div_ofNat ht_lt]
  change (if (r : Int) = ((cfg.rankOf t.val : Nat) : Int) ∧ (e : Int) = ((topkIds t.val : Nat) : Int)
    then i32Add (cntI r e) 1 else cntI r e) = _
  simp only [Int.ofNat_inj]
  by_cases hre : r = cfg.rankOf t.val ∧ e = topkIds t.val
  · rw [if_pos hre, if_pos hre, hagree r e]
    rcases hre with ⟨rfl, rfl⟩
    rw [i32Add_eq]
    · exact_mod_cast rfl
    · unfold InInt32 i32Min i32Max; omega
  · rw [if_neg hre, if_neg hre, hagree r e]

private theorem foldl_histStep_le_countBucket (cfg : RoutingConfig) (topkIds : Nat → Nat)
    {l : List (Fin cfg.M)} (hnodup : l.Nodup) (r e : Nat) :
    l.foldl (histStep cfg topkIds) (fun _ _ => 0) r e ≤ countBucket cfg topkIds r e := by
  have hrec : ∀ (l : List (Fin cfg.M)),
      l.foldl (histStep cfg topkIds) (fun _ _ => 0) r e =
        (l.filter (fun t => decide (cfg.rankOf t.val = r ∧ topkIds t.val = e))).length := by
    intro l
    induction l using List.reverseRecOn with
    | nil => simp
    | append_singleton l a ih =>
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil, List.filter_append, List.length_append]
      change (if r = cfg.rankOf a.val ∧ e = topkIds a.val
        then l.foldl (histStep cfg topkIds) (fun _ _ => 0) r e + 1
        else l.foldl (histStep cfg topkIds) (fun _ _ => 0) r e) = _
      by_cases h : r = cfg.rankOf a.val ∧ e = topkIds a.val
      · have h' : cfg.rankOf a.val = r ∧ topkIds a.val = e := ⟨h.1.symm, h.2.symm⟩
        rw [if_pos h, ih]
        simp [h']
      · have h' : ¬ (cfg.rankOf a.val = r ∧ topkIds a.val = e) := fun ⟨h1, h2⟩ => h ⟨h1.symm, h2.symm⟩
        rw [if_neg h, ih]
        simp [h']
  rw [hrec]
  unfold countBucket
  rw [← List.toFinset_card_of_nodup (hnodup.filter _)]
  apply Finset.card_le_card
  intro t ht
  simp only [List.mem_toFinset, List.mem_filter, decide_eq_true_eq] at ht
  simp [ht.2]

/-- Phase 2 (`runHistPhaseI32`) agrees identically with `runHistPhase` on any `Nodup` schedule. -/
theorem runHistPhaseI32_eq (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (schedHist : List (Fin cfg.M)) {localTpSize ntilesNextPow2 : Nat}
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hvalid : ValidTopkIds cfg topkIds)
    (hnodup : schedHist.Nodup) :
    ∀ r e, runHistPhaseI32 cfg topkIds schedHist r e = (runHistPhase cfg topkIds schedHist r e : Int) := by
  obtain ⟨-, -, hmpr, hm⟩ := setup_scalars_i32_eq cfg hno
  unfold runHistPhaseI32 runHistPhase
  rw [hmpr, hm]
  induction schedHist using List.reverseRecOn with
  | nil => intro _ _; rfl
  | append_singleton l t ih =>
    intro r e
    have hnd_l : l.Nodup := (List.nodup_append.mp hnodup).1
    have ht_nmem : t ∉ l := fun hm =>
      (List.nodup_append.mp hnodup).2.2 t hm t (List.mem_singleton.mpr rfl) rfl
    rw [List.foldl_append, List.foldl_cons, List.foldl_nil,
      List.foldl_append, List.foldl_cons, List.foldl_nil]
    have hbnd : l.foldl (histStep cfg topkIds) (fun _ _ => 0) (cfg.rankOf t.val) (topkIds t.val) + 1 < 2 ^ 31 := by
      have hle := foldl_histStep_le_countBucket cfg topkIds hnodup (cfg.rankOf t.val) (topkIds t.val)
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil] at hle
      unfold histStep at hle
      rw [if_pos ⟨rfl, rfl⟩] at hle
      exact lt_of_le_of_lt (le_trans hle (Int32NoOverflow.countBucket_le_M topkIds _ _)) hno.M_lt
    exact histStepI32_eq_of_lt cfg topkIds hno hvalid _ _ t (ih hnd_l) hbnd r e

/-- Phase 3 `int32` agreement on exact `countBucket` histograms. -/
theorem middlePhaseI32_eq (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (histI : HistI32) {localTpSize ntilesNextPow2 : Nat}
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hvalid : ValidTopkIds cfg topkIds)
    (hhist : ∀ r e, histI r e = (countBucket cfg topkIds r e : Int)) :
    (∀ e, ntokensByExpertFromI32 cfg histI e = (countExpert cfg topkIds e : Int)) ∧
    (∀ e, ntokensPadByExpertFromI32 cfg histI e = (padCountExpert cfg topkIds e : Int)) ∧
    (∀ e < cfg.numExperts, ntokensPadByExpertAccFromI32 cfg histI e = (ntokensPadByExpertAcc cfg topkIds e : Int)) ∧
    (∀ e, ∀ r < cfg.tpSize, ntokensByExpertByRankAccFromI32 histI e r = (ntokensByExpertByRankAcc cfg topkIds e r : Int)) ∧
    mPadFromI32 cfg histI = (mPad cfg topkIds : Int) := by
  have hbyE : ∀ e, ntokensByExpertFromI32 cfg histI e = (countExpert cfg topkIds e : Int) := by
    intro e
    unfold ntokensByExpertFromI32 histTransposeI32
    have hsum : ∑ r ∈ Finset.range cfg.tpSize, countBucket cfg topkIds r e < 2 ^ 31 := by
      rw [sum_countBucket_eq_countExpert]
      exact lt_of_le_of_lt (Int32NoOverflow.countExpert_le_M topkIds e) hno.M_lt
    have h := (i32RangeSum_eq_nat (fun r => histI r e) (fun r => countBucket cfg topkIds r e)
      cfg.tpSize (fun r _ => hhist r e) hsum).2
    rw [sum_countBucket_eq_countExpert] at h
    exact h
  have hpadE : ∀ e, ntokensPadByExpertFromI32 cfg histI e = (padCountExpert cfg topkIds e : Int) := by
    intro e
    unfold ntokensPadByExpertFromI32 padCountExpert padTilesExpert
    rw [hbyE e, wrapI32_ofNat hno.tileSizeM_lt,
      i32Cdiv_ofNat cfg.posTile (hno.countExpert_add_tile_lt topkIds e), i32Mul_eq]
    · exact_mod_cast rfl
    · have hle : Routing.cdiv (countExpert cfg topkIds e) cfg.tileSizeM * cfg.tileSizeM ≤
          countExpert cfg topkIds e + cfg.tileSizeM - 1 := cdiv_mul_le _ _
      have hlt := hno.countExpert_add_tile_lt topkIds e
      unfold InInt32 i32Min i32Max
      have : ((Routing.cdiv (countExpert cfg topkIds e) cfg.tileSizeM : Nat) : Int) *
          (cfg.tileSizeM : Int) =
          ((Routing.cdiv (countExpert cfg topkIds e) cfg.tileSizeM * cfg.tileSizeM : Nat) : Int) := by
        exact_mod_cast rfl
      rw [this]
      omega
  have hpadAcc : ∀ e < cfg.numExperts,
      ntokensPadByExpertAccFromI32 cfg histI e = (ntokensPadByExpertAcc cfg topkIds e : Int) := by
    intro e he
    unfold ntokensPadByExpertAccFromI32 ntokensPadByExpertAcc
    have hsum : ∑ e' ∈ Finset.range (e + 1), padCountExpert cfg topkIds e' < 2 ^ 31 :=
      lt_of_le_of_lt (Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_of_lt he)))
        (hno.mPad_lt hvalid)
    exact (i32RangeSum_eq_nat _ _ (e + 1) (fun e' _ => hpadE e') hsum).2
  have hrankAcc : ∀ e, ∀ r < cfg.tpSize,
      ntokensByExpertByRankAccFromI32 histI e r = (ntokensByExpertByRankAcc cfg topkIds e r : Int) := by
    intro e r hr
    unfold ntokensByExpertByRankAccFromI32 histTransposeI32 ntokensByExpertByRankAcc
    have hsum : ∑ r' ∈ Finset.range (r + 1), countBucket cfg topkIds r' e < 2 ^ 31 := by
      have hle : ∑ r' ∈ Finset.range (r + 1), countBucket cfg topkIds r' e ≤
          ∑ r' ∈ Finset.range cfg.tpSize, countBucket cfg topkIds r' e :=
        Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_of_lt hr))
      rw [sum_countBucket_eq_countExpert] at hle
      exact lt_of_le_of_lt (le_trans hle (Int32NoOverflow.countExpert_le_M topkIds e)) hno.M_lt
    exact (i32RangeSum_eq_nat _ _ (r + 1) (fun r' _ => hhist r' e) hsum).2
  have hmp : mPadFromI32 cfg histI = (mPad cfg topkIds : Int) := by
    unfold mPadFromI32 mPad
    exact (i32RangeSum_eq_nat _ _ cfg.numExperts (fun e' _ => hpadE e') (hno.mPad_lt hvalid)).2
  exact ⟨hbyE, hpadE, hpadAcc, hrankAcc, hmp⟩

private theorem inInt32_sub_one_succ {k : Nat} (hk : k + 1 < 2 ^ 31) :
    InInt32 (((k + 1 : Nat) : Int) - 1) := by
  unfold InInt32 i32Min i32Max
  omega

private theorem scatterStepI32_fst (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (mI32 mPerRankI32 : Int) (padAccI : Nat → Int) (rankAccI : Nat → Nat → Int)
    (stI : HistI32 × (Nat → Int)) (t : Fin cfg.M) (hlt : wrapI32 (t.val : Int) < mI32) :
    (scatterStepI32 cfg topkIds mI32 mPerRankI32 padAccI rankAccI stI t).1 =
      histStepI32 cfg topkIds mI32 mPerRankI32 stI.1 t := by
  unfold scatterStepI32
  dsimp only
  rw [if_pos hlt]

private theorem scatterStepI32_snd (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (mI32 mPerRankI32 : Int) (padAccI : Nat → Int) (rankAccI : Nat → Nat → Int)
    (stI : HistI32 × (Nat → Int)) (t : Fin cfg.M) (hlt : wrapI32 (t.val : Int) < mI32) (o : Nat) :
    (scatterStepI32 cfg topkIds mI32 mPerRankI32 padAccI rankAccI stI t).2 o =
      let off := wrapI32 (t.val : Int)
      let eI32 := wrapI32 (topkIds t.val : Int)
      let rI32 := i32Div off mPerRankI32
      let offByExpertPad := if eI32 = 0 then 0 else padAccI (i32Sub eI32 1).toNat
      let offInExpertByRank := if rI32 = 0 then 0 else rankAccI eI32.toNat (i32Sub rI32 1).toNat
      let tokIdx := stI.1 rI32.toNat eI32.toNat
      let dst := i32Add (i32Add offByExpertPad offInExpertByRank) tokIdx
      if (o : Int) = dst then off else stI.2 o := by
  unfold scatterStepI32
  dsimp only
  rw [if_pos hlt]

private theorem i32_excl_lookup (fI : Nat → Int) (fN : Nat → Nat) (idx N : Nat)
    (hidx : idx < N) (hN : N < 2 ^ 31) (hf : ∀ k < N, fI k = (fN k : Int)) :
    (if (idx : Int) = 0 then (0 : Int) else fI (i32Sub (idx : Int) 1).toNat) =
      ((if idx = 0 then 0 else fN (idx - 1) : Nat) : Int) := by
  cases idx with
  | zero => simp
  | succ k =>
    have hk_lt : k + 1 < 2 ^ 31 := lt_trans hidx hN
    have hsub : i32Sub ((k + 1 : Nat) : Int) 1 = (k : Int) := by
      rw [i32Sub_eq (inInt32_sub_one_succ hk_lt)]; omega
    simp only [Nat.cast_eq_zero, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, hsub,
      Int.toNat_natCast, Nat.add_sub_cancel]
    exact hf k (Nat.lt_of_succ_lt hidx)

private theorem i32Add3_ofNat (a b c : Nat) (h : a + b + c < 2 ^ 31) :
    i32Add (i32Add (a : Int) (b : Int)) (c : Int) = ((a + b + c : Nat) : Int) := by
  have hab : a + b < 2 ^ 31 := Nat.lt_of_le_of_lt (Nat.le_add_right _ c) h
  have h1 : i32Add (a : Int) (b : Int) = ((a + b : Nat) : Int) := by
    have hc : (a : Int) + (b : Int) = ((a + b : Nat) : Int) := (Int.natCast_add a b).symm
    rw [i32Add_eq (hc.symm ▸ inInt32_ofNat hab), hc]
  rw [h1]
  have hc2 : ((a + b : Nat) : Int) + (c : Int) = ((a + b + c : Nat) : Int) :=
    (Int.natCast_add (a + b) c).symm
  rw [i32Add_eq (hc2.symm ▸ inInt32_ofNat h), hc2]

private theorem scatterStepI32_eq (cfg : RoutingConfig) (topkIds : Nat → Nat)
    {localTpSize ntilesNextPow2 : Nat}
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hvalid : ValidTopkIds cfg topkIds)
    (padAccI : Nat → Int) (rankAccI : Nat → Nat → Int)
    (hpadAcc : ∀ e < cfg.numExperts, padAccI e = (ntokensPadByExpertAcc cfg topkIds e : Int))
    (hrankAcc : ∀ e, ∀ r < cfg.tpSize, rankAccI e r = (ntokensByExpertByRankAcc cfg topkIds e r : Int))
    (stN : Hist × (Nat → Int)) (stI : HistI32 × (Nat → Int)) (t : Fin cfg.M)
    (hcnt : ∀ r e, stI.1 r e = (stN.1 r e : Int))
    (harr : stI.2 = stN.2)
    (hk_lt : stN.1 (cfg.rankOf t.val) (topkIds t.val) < countBucket cfg topkIds (cfg.rankOf t.val) (topkIds t.val)) :
    let resI := scatterStepI32 cfg topkIds (cfg.M : Int) (cfg.mPerRank : Int) padAccI rankAccI stI t
    let resN := scatterStep cfg topkIds (ntokensPadByExpertAcc cfg topkIds)
      (ntokensByExpertByRankAcc cfg topkIds) stN t
    (∀ r e, resI.1 r e = (resN.1 r e : Int)) ∧ resI.2 = resN.2 := by
  dsimp only
  have ht_lt : t.val < 2 ^ 31 := lt_trans t.isLt hno.M_lt
  have ht_wrap_lt : wrapI32 (t.val : Int) < (cfg.M : Int) := by
    rw [wrapI32_ofNat ht_lt]; exact Int.ofNat_lt.mpr t.isLt
  have he : topkIds t.val < cfg.numExperts := hvalid t.val t.isLt
  have hr : cfg.rankOf t.val < cfg.tpSize := cfg.rankOf_lt t.isLt
  have he_lt : topkIds t.val < 2 ^ 31 := lt_trans he hno.numExperts_lt
  have hcnt_bnd : stN.1 (cfg.rankOf t.val) (topkIds t.val) + 1 < 2 ^ 31 :=
    lt_of_le_of_lt (le_trans hk_lt (Int32NoOverflow.countBucket_le_M topkIds _ _)) hno.M_lt
  have h1 : ∀ r e, (scatterStepI32 cfg topkIds (cfg.M : Int) (cfg.mPerRank : Int)
      padAccI rankAccI stI t).1 r e =
      ((scatterStep cfg topkIds (ntokensPadByExpertAcc cfg topkIds)
        (ntokensByExpertByRankAcc cfg topkIds) stN t).1 r e : Int) := by
    intro r e
    rw [scatterStepI32_fst cfg topkIds (cfg.M : Int) (cfg.mPerRank : Int) padAccI rankAccI stI t ht_wrap_lt]
    exact histStepI32_eq_of_lt cfg topkIds hno hvalid stN.1 stI.1 t hcnt hcnt_bnd r e
  refine ⟨h1, ?_⟩
  have hdst_lt : (if topkIds t.val = 0 then 0 else ntokensPadByExpertAcc cfg topkIds (topkIds t.val - 1)) +
      (if cfg.rankOf t.val = 0 then 0 else ntokensByExpertByRankAcc cfg topkIds (topkIds t.val) (cfg.rankOf t.val - 1)) +
      stN.1 (cfg.rankOf t.val) (topkIds t.val) < 2 ^ 31 := by
    rw [expertPadStart_eq_acc, rankStart_eq_acc]
    have ha := rankStart_add_count_le cfg topkIds (topkIds t.val) hr
    have hb := countExpert_le_padCountExpert cfg topkIds (topkIds t.val)
    have hc : expertPadStart cfg topkIds (topkIds t.val + 1) ≤ mPad cfg topkIds :=
      expertPadStart_mono cfg topkIds (Nat.succ_le_of_lt he)
    rw [expertPadStart_succ] at hc
    have hm := hno.mPad_lt hvalid
    have hsum1 : rankStart cfg topkIds (topkIds t.val) (cfg.rankOf t.val) +
        stN.1 (cfg.rankOf t.val) (topkIds t.val) < padCountExpert cfg topkIds (topkIds t.val) :=
      Nat.lt_of_lt_of_le (Nat.add_lt_add_left hk_lt _) (le_trans ha hb)
    have hsum2 : expertPadStart cfg topkIds (topkIds t.val) +
        (rankStart cfg topkIds (topkIds t.val) (cfg.rankOf t.val) +
          stN.1 (cfg.rankOf t.val) (topkIds t.val)) <
        expertPadStart cfg topkIds (topkIds t.val) + padCountExpert cfg topkIds (topkIds t.val) :=
      Nat.add_lt_add_left hsum1 _
    rw [← Nat.add_assoc] at hsum2
    exact lt_of_lt_of_le hsum2 (le_trans hc (Nat.le_of_lt hm))
  have hoffE := i32_excl_lookup padAccI (ntokensPadByExpertAcc cfg topkIds) (topkIds t.val)
    cfg.numExperts he hno.numExperts_lt hpadAcc
  have hoffR := i32_excl_lookup (rankAccI (topkIds t.val)) (ntokensByExpertByRankAcc cfg topkIds (topkIds t.val))
    (cfg.rankOf t.val) cfg.tpSize hr hno.tpSize_lt (hrankAcc (topkIds t.val))
  funext o
  rw [scatterStepI32_snd cfg topkIds (cfg.M : Int) (cfg.mPerRank : Int) padAccI rankAccI stI t ht_wrap_lt o]
  unfold scatterStep
  dsimp only
  rw [wrapI32_ofNat ht_lt, wrapI32_ofNat he_lt, i32Div_ofNat ht_lt]
  change (if (o : Int) = i32Add (i32Add
      (if (topkIds t.val : Int) = 0 then 0 else padAccI (i32Sub (topkIds t.val : Int) 1).toNat)
      (if (cfg.rankOf t.val : Int) = 0 then 0 else rankAccI (topkIds t.val : Int).toNat (i32Sub (cfg.rankOf t.val : Int) 1).toNat))
      (stI.1 (cfg.rankOf t.val : Int).toNat (topkIds t.val : Int).toNat)
    then (t.val : Int) else stI.2 o) = _
  rw [Int.toNat_natCast, Int.toNat_natCast, hoffE, hoffR, hcnt (cfg.rankOf t.val) (topkIds t.val),
    i32Add3_ofNat _ _ _ hdst_lt, harr]
  simp only [Int.ofNat_inj]

/-- **Part 1 exact `int32` agreement theorem**: under `Int32NoOverflow`, `runCalcSortedGatherIndexI32`
agrees identically with `runCalcSortedGatherIndex` for ANY `ValidTopkIds`, ANY stale memory, and
ANY pair of atomic schedules `(schedHist, schedScatter)`. -/
theorem runCalcSortedGatherIndexI32_eq (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (stale : Nat → Int) (schedHist schedScatter : List (Fin cfg.M))
    {localTpSize ntilesNextPow2 : Nat}
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hvalid : ValidTopkIds cfg topkIds)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter) :
    let outI := runCalcSortedGatherIndexI32 cfg topkIds stale schedHist schedScatter
    let outN := runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter
    (∀ r e, outI.1 r e = (outN.1 r e : Int)) ∧
    outI.2.1 = (outN.2.1 : Int) ∧
    outI.2.2 = outN.2.2 := by
  dsimp only
  rw [runCalcSortedGatherIndex_eq_of_histSchedule cfg topkIds stale schedHist schedScatter hHist]
  unfold runCalcSortedGatherIndexI32
  dsimp only
  have hhistI : ∀ r e, runHistPhaseI32 cfg topkIds schedHist r e = (countBucket cfg topkIds r e : Int) := by
    intro r e
    rw [runHistPhaseI32_eq cfg topkIds schedHist hno hvalid hHist.1,
      histPhase_order_independent cfg topkIds schedHist hHist r e]
  obtain ⟨-, -, hpadAcc, hrankAcc, hmp⟩ := middlePhaseI32_eq cfg topkIds _ hno hvalid hhistI
  have hinit : padInitBufferI32 (mPadFromI32 cfg (runHistPhaseI32 cfg topkIds schedHist)) stale =
      padInitBuffer (mPad cfg topkIds) stale := by
    rw [hmp]
    funext o
    unfold padInitBufferI32 padInitBuffer
    rw [padSentinelI32_eq]
    simp only [Int.ofNat_lt]
  rw [hinit, hmp]
  obtain ⟨-, -, hmpr, hm⟩ := setup_scalars_i32_eq cfg hno
  unfold runScatterPhaseI32 runScatterPhase
  dsimp only
  rw [hmpr, hm]
  set padAccI := ntokensPadByExpertAccFromI32 cfg (runHistPhaseI32 cfg topkIds schedHist)
  set rankAccI := ntokensByExpertByRankAccFromI32 (runHistPhaseI32 cfg topkIds schedHist)
  set init := padInitBuffer (mPad cfg topkIds) stale
  have hfold : ∀ (l : List (Fin cfg.M)), l.Nodup →
      let rI := l.foldl (scatterStepI32 cfg topkIds (cfg.M : Int) (cfg.mPerRank : Int) padAccI rankAccI)
        (fun _ _ => 0, init)
      let rN := l.foldl (scatterStep cfg topkIds (ntokensPadByExpertAcc cfg topkIds)
        (ntokensByExpertByRankAcc cfg topkIds)) (fun _ _ => 0, init)
      (∀ r e, rI.1 r e = (rN.1 r e : Int)) ∧ rI.2 = rN.2 := by
    intro l
    induction l using List.reverseRecOn with
    | nil => intro _; exact ⟨fun _ _ => rfl, rfl⟩
    | append_singleton l t ih =>
      intro hnd
      have hnd_l : l.Nodup := (List.nodup_append.mp hnd).1
      obtain ⟨hcnt, harr⟩ := ih hnd_l
      dsimp only
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil,
        List.foldl_append, List.foldl_cons, List.foldl_nil]
      have hfst_eq : ∀ (m : List (Fin cfg.M)),
          (m.foldl (scatterStep cfg topkIds (ntokensPadByExpertAcc cfg topkIds)
            (ntokensByExpertByRankAcc cfg topkIds)) (fun _ _ => 0, init)).1 =
          m.foldl (histStep cfg topkIds) (fun _ _ => 0) := by
        intro m
        induction m using List.reverseRecOn with
        | nil => rfl
        | append_singleton m x ihm =>
          rw [List.foldl_append, List.foldl_cons, List.foldl_nil,
            List.foldl_append, List.foldl_cons, List.foldl_nil]
          change histStep cfg topkIds _ x = histStep cfg topkIds _ x
          rw [ihm]
      have hk_lt : (l.foldl (scatterStep cfg topkIds (ntokensPadByExpertAcc cfg topkIds)
          (ntokensByExpertByRankAcc cfg topkIds)) (fun _ _ => 0, init)).1
          (cfg.rankOf t.val) (topkIds t.val) <
          countBucket cfg topkIds (cfg.rankOf t.val) (topkIds t.val) := by
        rw [hfst_eq l]
        have hle := foldl_histStep_le_countBucket cfg topkIds hnd (cfg.rankOf t.val) (topkIds t.val)
        rw [List.foldl_append, List.foldl_cons, List.foldl_nil] at hle
        change (if cfg.rankOf t.val = cfg.rankOf t.val ∧ topkIds t.val = topkIds t.val
          then l.foldl (histStep cfg topkIds) (fun _ _ => 0) (cfg.rankOf t.val) (topkIds t.val) + 1
          else l.foldl (histStep cfg topkIds) (fun _ _ => 0) (cfg.rankOf t.val) (topkIds t.val)) ≤ _ at hle
        rw [if_pos ⟨rfl, rfl⟩] at hle
        exact Nat.lt_of_succ_le hle
      exact scatterStepI32_eq cfg topkIds hno hvalid padAccI rankAccI hpadAcc hrankAcc _ _ t
        hcnt harr hk_lt
  obtain ⟨hc, hs⟩ := hfold schedScatter hScatter.1
  exact ⟨hc, rfl, hs⟩

#axiomsClean runCalcSortedGatherIndexI32_eq

/--
info: Trust assumptions used by runCalcSortedGatherIndexI32_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions runCalcSortedGatherIndexI32_eq

/-! ## Section 4: Explicit `int32` model of `threadblock_swizzle_ag_moe_kernel` -/

/-- `common_ops.bisect_right_kernel` loop in `int32`. -/
def bisectRightLoopI32 (arr : Nat → Int) (v : Int) : Nat → Int
  | 0 => -1
  | n + 1 =>
    let idx := bisectRightLoopI32 arr v n
    if idx ≥ 0 then idx else if arr n > v then wrapI32 (n : Int) else -1

/-- `common_ops.bisect_right_kernel` in `int32`. -/
def bisectRightI32 (arr : Nat → Int) (v : Int) (N : Nat) : Int :=
  let idx := bisectRightLoopI32 arr v N
  if idx = -1 then wrapI32 (N : Int) else idx

/-- `bisect_right_with_offset_kernel` in `int32` (`threadblock_swizzle_ag_moe_triton.py:84-95`). -/
def bisectRightWithOffsetI32 (arr : Nat → Int) (v : Int) (N : Nat) : Int × Int × Int :=
  let idx := bisectRightI32 arr v N
  let off := if idx = 0 then 0 else arr (i32Sub idx 1).toNat
  (idx, off, i32Sub v off)

/-- `local_segment_to_local_stage` in `int32` (`threadblock_swizzle_ag_moe_triton.py:44-45`). -/
def localSegmentToLocalStageI32 (segment rank localTpSize : Int) : Int :=
  i32Mod (i32Add (i32Sub segment rank) localTpSize) localTpSize

/-- `segment_to_stage` in `int32` (`threadblock_swizzle_ag_moe_triton.py:49-54`). -/
def segmentToStageI32 (segment rank tpSize localTpSize : Int) : Int :=
  let nnodes := i32Div tpSize localTpSize
  let snode := i32Div segment localTpSize
  let node := i32Div rank localTpSize
  let offNode := i32Mod (i32Add (i32Sub snode node) nnodes) nnodes
  i32Add (i32Mul offNode localTpSize) (localSegmentToLocalStageI32 segment rank localTpSize)

/-- `get_tile_stage` in `int32` (`threadblock_swizzle_ag_moe_triton.py:58-80`). -/
def getTileStageI32 (tiledM rank tpSize localTpSize blockSizeM : Int) (tpSizeNat : Nat)
    (ntokensByRankAcc : Nat → Int) : Int × Int × Int :=
  let ntokensThisExpert := ntokensByRankAcc (i32Sub tpSize 1).toNat
  let globalMStart := if rank = 0 then 0 else ntokensByRankAcc (i32Sub rank 1).toNat
  let globalTiledMStart := i32Cdiv globalMStart blockSizeM
  let mStart := i32Mul tiledM blockSizeM
  let mEnd := i32Sub (min (i32Add mStart blockSizeM) ntokensThisExpert) 1
  let segStart := bisectRightI32 ntokensByRankAcc mStart tpSizeNat
  let segEnd := bisectRightI32 ntokensByRankAcc mEnd tpSizeNat
  let st0 := segmentToStageI32 segEnd rank tpSize localTpSize
  let st :=
    if tiledM = i32Sub globalTiledMStart 1 ∧ i32Mod globalTiledMStart blockSizeM ≠ 0 then
      i32Sub tpSize 1
    else
      st0
  (st, segStart, segEnd)

/-- Outputs written by the `int32` swizzle kernel model (`ntiles` is signed `int32`). -/
structure SwizzleOutputsI32 where
  expertIds : Nat → Int
  tiledM : Nat → Int
  segmentStart : Nat → Int
  segmentEnd : Nat → Int
  ntiles : Int

/-- Per-(expert, stage) `int32` tile counter table (`ntiles_by_expert_by_stage`). -/
abbrev StageHistI32 := Nat → Nat → Int

/-- Phase A tile count per expert in `int32` (`ntiles_by_expert`, L157). -/
def ntilesByExpertFromI32 (cfg : RoutingConfig) (hist : HistI32) (e : Nat) : Int :=
  i32Cdiv (ntokensByExpertFromI32 cfg hist e) (wrapI32 (cfg.tileSizeM : Int))

/-- Phase A inclusive expert tile prefix sum in `int32` (`ntiles_by_expert_acc`, L158). -/
def ntilesByExpertAccFromI32 (cfg : RoutingConfig) (hist : HistI32) (e : Nat) : Int :=
  i32RangeSum (fun e' => ntilesByExpertFromI32 cfg hist e') (e + 1)

/-- Phase A total tile count in `int32` (`ntiles`, L159). -/
def ntilesFromI32 (cfg : RoutingConfig) (hist : HistI32) : Int :=
  i32RangeSum (fun e => ntilesByExpertFromI32 cfg hist e) cfg.numExperts

/-- Phase C relaxed GPU `tl.atomic_add(..., 1)` step in `int32` (L186). -/
def stageHistStepI32 (expertOf stageOf : Nat → Int)
    (st : StageHistI32 × (Nat → Int)) (u : Nat) : StageHistI32 × (Nat → Int) :=
  let e := expertOf u
  let s := stageOf u
  let old := st.1 e.toNat s.toNat
  (fun e' s' => if (e' : Int) = e ∧ (s' : Int) = s then i32Add (st.1 e' s') 1 else st.1 e' s',
   fun u' => if u' = u then old else st.2 u')

/-- Phase C stage histogram in `int32` (L184–188). -/
def runStageHistPhaseI32 (expertOf stageOf : Nat → Int) (initCnt : StageHistI32)
    (activeLanes : List Nat) : StageHistI32 × (Nat → Int) :=
  activeLanes.foldl (stageHistStepI32 expertOf stageOf) (initCnt, fun _ => 0)

/-- Phase D inclusive stage prefix sum in `int32` (`ntiles_by_expert_by_stage_acc`, L193). -/
def ntilesByExpertByStageAccFromI32 (cnt : StageHistI32) (e s : Nat) : Int :=
  i32RangeSum (fun s' => cnt e s') (s + 1)

/-- Phase D exclusive stage offset in `int32` (`off_in_expert_by_stage`, L202–206). -/
def offInExpertByStageFromI32 (cnt : StageHistI32) (e : Nat) (s : Int) : Int :=
  if s = 0 then 0 else ntilesByExpertByStageAccFromI32 cnt e (i32Sub s 1).toNat

/-- Phase E masked scatter stores in `int32` (L211–214). -/
def scatterSwizzleOutputsI32 (expertOf segStartOf segEndOf dstOf : Nat → Int)
    (stale : SwizzleStale) (ntiles : Int) (activeLanes : List Nat) : SwizzleOutputsI32 :=
  activeLanes.foldl
    (fun out u =>
      let pm := dstOf u
      { expertIds := fun p => if (p : Int) = pm then expertOf u else out.expertIds p
        tiledM := fun p => if (p : Int) = pm then wrapI32 (u : Int) else out.tiledM p
        segmentStart := fun p => if (p : Int) = pm then segStartOf u else out.segmentStart p
        segmentEnd := fun p => if (p : Int) = pm then segEndOf u else out.segmentEnd p
        ntiles := out.ntiles })
    { expertIds := stale.expertIds
      tiledM := stale.tiledM
      segmentStart := stale.segmentStart
      segmentEnd := stale.segmentEnd
      ntiles := ntiles }

/-- Complete 5-phase `int32` two's-complement model of `threadblock_swizzle_ag_moe_kernel`. -/
def runThreadblockSwizzleI32 (cfg : RoutingConfig) (hist : HistI32)
    (rank localTpSize ntilesNextPow2 : Nat) (stale : SwizzleStale)
    (schedSwiz : List Nat) : SwizzleOutputsI32 :=
  let nt := ntilesFromI32 cfg hist
  let accTiles := ntilesByExpertAccFromI32 cfg hist
  let accRank := ntokensByExpertByRankAccFromI32 hist
  let bisectOf : Nat → Int × Int × Int := fun u => bisectRightWithOffsetI32 accTiles (wrapI32 (u : Int)) cfg.numExperts
  let expertOf : Nat → Int := fun u => (bisectOf u).1
  let offByExpertOf : Nat → Int := fun u => (bisectOf u).2.1
  let offInExpertOf : Nat → Int := fun u => (bisectOf u).2.2
  let stageTri : Nat → Int × Int × Int := fun u =>
    getTileStageI32 (offInExpertOf u) (wrapI32 (rank : Int)) (wrapI32 (cfg.tpSize : Int))
      (wrapI32 (localTpSize : Int)) (wrapI32 (cfg.tileSizeM : Int)) cfg.tpSize
      (accRank (expertOf u).toNat)
  let stageOf : Nat → Int := fun u => (stageTri u).1
  let segStartOf : Nat → Int := fun u => (stageTri u).2.1
  let segEndOf : Nat → Int := fun u => (stageTri u).2.2
  let activeLanes : List Nat :=
    schedSwiz.filter (fun (u : Nat) => decide (wrapI32 (u : Int) < nt ∧ u < ntilesNextPow2))
  let (stageCnt, offInStageOf) := runStageHistPhaseI32 expertOf stageOf (fun _ _ => 0) activeLanes
  let dstOf : Nat → Int := fun u =>
    i32Add (i32Add (offByExpertOf u)
      (offInExpertByStageFromI32 stageCnt (expertOf u).toNat (stageOf u)))
      (offInStageOf u)
  scatterSwizzleOutputsI32 expertOf segStartOf segEndOf dstOf stale nt activeLanes

/-- Composed two-kernel `int32` two's-complement routing + swizzle pipeline. -/
def runRoutingAndSwizzleI32 (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (rank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwiz : List Nat) :
    (Nat → Int) × SwizzleOutputsI32 :=
  let out1 := runCalcSortedGatherIndexI32 cfg topkIds staleSorted schedHist schedScatter
  let out2 := runThreadblockSwizzleI32 cfg out1.1 rank localTpSize ntilesNextPow2 staleSwiz schedSwiz
  (out1.2.2, out2)

/-! ### Exact `int32` agreement for helper functions and `runThreadblockSwizzleI32` -/

theorem bisectRightLoopI32_eq (arrI : Nat → Int) (arrN : Nat → Nat) (v N : Nat)
    (hN : N < 2 ^ 31)
    (harr : ∀ i < N, arrI i = (arrN i : Int)) :
    bisectRightLoopI32 arrI (v : Int) N = bisectRightLoop arrN v N := by
  induction N with
  | zero => rfl
  | succ k ih =>
    unfold bisectRightLoopI32 bisectRightLoop
    rw [ih (by omega) (fun i hi => harr i (Nat.lt_succ_of_lt hi))]
    rw [harr k (Nat.lt_succ_self k), wrapI32_ofNat (by omega)]
    simp only [Int.ofNat_lt]

private theorem bisectRightLoop_negOne_or_nonneg (arrN : Nat → Nat) (v : Nat) :
    ∀ N, bisectRightLoop arrN v N = -1 ∨ 0 ≤ bisectRightLoop arrN v N := by
  intro N
  induction N with
  | zero => left; rfl
  | succ k ih =>
    unfold bisectRightLoop
    rcases ih with hneg | hpos
    · rw [hneg]
      by_cases hgt : arrN k > v
      · right; simp [hgt]
      · left; simp [hgt]
    · right; simp [hpos]

theorem bisectRightI32_eq (arrI : Nat → Int) (arrN : Nat → Nat) (v N : Nat)
    (hN : N < 2 ^ 31)
    (harr : ∀ i < N, arrI i = (arrN i : Int)) :
    bisectRightI32 arrI (v : Int) N = (bisectRight arrN v N : Int) := by
  unfold bisectRightI32 bisectRight
  rw [bisectRightLoopI32_eq arrI arrN v N hN harr, wrapI32_ofNat hN]
  rcases bisectRightLoop_negOne_or_nonneg arrN v N with hneg | hpos
  · rw [hneg]; simp
  · rw [if_neg (by omega), if_neg (by omega), Int.toNat_of_nonneg hpos]

theorem bisectRightWithOffsetI32_eq (arrI : Nat → Int) (arrN : Nat → Nat) (start : Nat → Nat)
    (v N : Nat)
    (hN : N < 2 ^ 31) (hv31 : v < 2 ^ 31)
    (h0 : start 0 = 0)
    (hacc : ∀ i, arrN i = start (i + 1))
    (hv : v < start N)
    (harr : ∀ i < N, arrI i = (arrN i : Int)) :
    let rI := bisectRightWithOffsetI32 arrI (v : Int) N
    let rN := bisectRightWithOffset arrN v N
    rI.1 = (rN.1 : Int) ∧ rI.2.1 = (rN.2.1 : Int) ∧ rI.2.2 = (rN.2.2 : Int) := by
  have hspec := bisectRight_prefixSum start arrN N v h0 hacc hv
  dsimp only at hspec
  unfold bisectRightWithOffsetI32 bisectRightWithOffset
  dsimp only
  rw [bisectRightI32_eq arrI arrN v N hN harr]
  refine ⟨rfl, ?_, ?_⟩
  · cases hidx : bisectRight arrN v N with
    | zero => simp
    | succ k =>
      have hk_lt : k < N := by rw [hidx] at hspec; omega
      have hsub : i32Sub ((k + 1 : Nat) : Int) 1 = (k : Int) := by
        rw [i32Sub_eq (by unfold InInt32 i32Min i32Max; omega)]; omega
      simp only [Nat.cast_eq_zero, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, hsub,
        Int.toNat_natCast, Nat.add_sub_cancel]
      exact harr k hk_lt
  · have hoff_eq : (if (bisectRight arrN v N : Int) = 0 then (0 : Int)
        else arrI (i32Sub (bisectRight arrN v N : Int) 1).toNat) =
        ((if bisectRight arrN v N = 0 then 0 else arrN (bisectRight arrN v N - 1) : Nat) : Int) := by
      cases hidx : bisectRight arrN v N with
      | zero => simp
      | succ k =>
        have hk_lt : k < N := by rw [hidx] at hspec; omega
        have hsub : i32Sub ((k + 1 : Nat) : Int) 1 = (k : Int) := by
          rw [i32Sub_eq (by unfold InInt32 i32Min i32Max; omega)]; omega
        simp only [Nat.cast_eq_zero, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, hsub,
          Int.toNat_natCast, Nat.add_sub_cancel]
        exact harr k hk_lt
    have hoff_le : (if bisectRight arrN v N = 0 then 0 else arrN (bisectRight arrN v N - 1)) ≤ v := by
      cases hidx : bisectRight arrN v N with
      | zero => simp
      | succ k =>
        simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel, hacc]
        rw [hidx] at hspec
        exact hspec.2.1
    rw [hoff_eq, i32Sub_eq (by unfold InInt32 i32Min i32Max; omega)]
    omega

theorem localSegmentToLocalStageI32_eq (segment rank tpSize localTpSize : Nat)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ tpSize)
    (hseg : segment < tpSize) (hrank : rank < tpSize)
    (hhalf : 2 * tpSize ≤ 2 ^ 31) :
    localSegmentToLocalStageI32 (segment : Int) (rank : Int) (localTpSize : Int) =
      localSegmentToLocalStage segment rank localTpSize := by
  have hloc_le : localTpSize ≤ tpSize := Nat.le_of_dvd (Nat.lt_of_le_of_lt (Nat.zero_le _) hrank) hdvd
  unfold localSegmentToLocalStageI32 localSegmentToLocalStage
  rw [i32Sub_eq (by unfold InInt32 i32Min i32Max; omega)]
  rw [i32Add_eq (by unfold InInt32 i32Min i32Max; omega)]
  exact i32Mod_eq hposL (by omega)

theorem segmentToStageI32_eq (segment rank tpSize localTpSize : Nat)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ tpSize)
    (hseg : segment < tpSize) (hrank : rank < tpSize)
    (hhalf : 2 * tpSize ≤ 2 ^ 31) :
    segmentToStageI32 (segment : Int) (rank : Int) (tpSize : Int) (localTpSize : Int) =
      (segmentToStage segment rank tpSize localTpSize : Int) := by
  have htp_pos : 0 < tpSize := Nat.lt_of_le_of_lt (Nat.zero_le _) hrank
  have hloc_le : localTpSize ≤ tpSize := Nat.le_of_dvd htp_pos hdvd
  set nnodes := tpSize / localTpSize with hnn_def
  set snode := segment / localTpSize with hsnode_def
  set node := rank / localTpSize with hnode_def
  have hnn_le : nnodes ≤ tpSize := Nat.div_le_self _ _
  have hnn_pos : 0 < nnodes := by
    have hmul : nnodes * localTpSize = tpSize := Nat.div_mul_cancel hdvd
    rcases Nat.eq_zero_or_pos nnodes with h0 | hp
    · rw [h0, Nat.zero_mul] at hmul; omega
    · exact hp
  have hsnode_lt : snode < nnodes := by
    rw [hsnode_def, hnn_def, Nat.div_lt_iff_lt_mul hposL, Nat.div_mul_cancel hdvd]; exact hseg
  have hnode_lt : node < nnodes := by
    rw [hnode_def, hnn_def, Nat.div_lt_iff_lt_mul hposL, Nat.div_mul_cancel hdvd]; exact hrank
  have hs0 : (0 : Int) ≤ (snode : Int) := Int.natCast_nonneg snode
  have hn0 : (0 : Int) ≤ (node : Int) := Int.natCast_nonneg node
  have hnn0 : (0 : Int) ≤ (nnodes : Int) := Int.natCast_nonneg nnodes
  have hsub_in : InInt32 ((snode : Int) - (node : Int)) := by unfold InInt32 i32Min i32Max; omega
  have hadd_nn_in : InInt32 ((snode : Int) - (node : Int) + (nnodes : Int)) := by
    unfold InInt32 i32Min i32Max; omega
  unfold segmentToStageI32 segmentToStage
  rw [i32Div_ofNat (by omega), i32Div_ofNat (by omega), i32Div_ofNat (by omega)]
  dsimp only
  rw [← hnn_def, ← hsnode_def, ← hnode_def]
  rw [i32Sub_eq hsub_in, i32Add_eq hadd_nn_in, i32Mod_eq hnn_pos (by omega)]
  rw [localSegmentToLocalStageI32_eq segment rank tpSize localTpSize hposL hdvd hseg hrank hhalf]
  set offN := Int.tmod ((snode : Int) - (node : Int) + (nnodes : Int)) (nnodes : Int)
  have hoffN_eq : offN = (((snode + nnodes - node) % nnodes : Nat) : Int) := by
    have h1 : (snode : Int) - (node : Int) + (nnodes : Int) = ((snode + nnodes - node : Nat) : Int) := by omega
    unfold offN
    rw [h1, ← Int.ofNat_tmod]
  have hoffN_lt : offN < (nnodes : Int) := by
    rw [hoffN_eq]
    exact Int.ofNat_lt.mpr (Nat.mod_lt _ hnn_pos)
  have hoffN_nonneg : 0 ≤ offN := by
    rw [hoffN_eq]; exact Int.natCast_nonneg _
  have hmul_in : InInt32 (offN * (localTpSize : Int)) := by
    have hmul_le : offN * (localTpSize : Int) ≤ (nnodes : Int) * (localTpSize : Int) :=
      Int.mul_le_mul_of_nonneg_right (le_of_lt hoffN_lt) (Int.natCast_nonneg _)
    have hmul_eq : (nnodes : Int) * (localTpSize : Int) = (tpSize : Int) := by
      exact_mod_cast Nat.div_mul_cancel hdvd
    have hmul_nonneg : 0 ≤ offN * (localTpSize : Int) := Int.mul_nonneg hoffN_nonneg (Int.natCast_nonneg _)
    unfold InInt32 i32Min i32Max; omega
  rw [i32Mul_eq hmul_in]
  have hbounds := segmentToStageInt_bounds segment rank tpSize localTpSize hposL hdvd hseg hrank
  have hadd_in : InInt32 (segmentToStageInt segment rank tpSize localTpSize) := by
    unfold InInt32 i32Min i32Max; omega
  have heq : offN * (localTpSize : Int) + localSegmentToLocalStage segment rank localTpSize =
      segmentToStageInt segment rank tpSize localTpSize := rfl
  change i32Add (offN * (localTpSize : Int)) (localSegmentToLocalStage segment rank localTpSize) =
    (segmentToStageInt segment rank tpSize localTpSize).toNat
  rw [i32Add_eq (heq.symm ▸ hadd_in), heq, Int.toNat_of_nonneg hbounds.1]

theorem getTileStageI32_eq (tiledM rank tpSize localTpSize blockSizeM : Nat)
    (start accN : Nat → Nat) (accI : Nat → Int)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ tpSize)
    (hrank : rank < tpSize) (hposBM : 0 < blockSizeM)
    (hhalf : 2 * tpSize ≤ 2 ^ 31)
    (hbm_lt : blockSizeM < 2 ^ 31)
    (hstart_add : start tpSize + blockSizeM < 2 ^ 31)
    (hm_pad : (tiledM + 1) * blockSizeM < 2 ^ 31)
    (h0 : start 0 = 0) (hacc : ∀ r, accN r = start (r + 1))
    (hmono : ∀ r₁ r₂, r₁ ≤ r₂ → start r₁ ≤ start r₂)
    (haccI : ∀ r < tpSize, accI r = (accN r : Int))
    (htiled : tiledM < Routing.cdiv (start tpSize) blockSizeM) :
    let rI := getTileStageI32 (tiledM : Int) (rank : Int) (tpSize : Int) (localTpSize : Int)
      (blockSizeM : Int) tpSize accI
    let rN := getTileStage tiledM rank tpSize localTpSize blockSizeM accN
    rI.1 = (rN.1 : Int) ∧ rI.2.1 = (rN.2.1 : Int) ∧ rI.2.2 = (rN.2.2 : Int) := by
  have hposTP : 0 < tpSize := Nat.lt_of_le_of_lt (Nat.zero_le _) hrank
  have htp_lt : tpSize < 2 ^ 31 := by omega
  have hacc_last : accN (tpSize - 1) = start tpSize := by
    rw [hacc, Nat.sub_add_cancel hposTP]
  have hmStart_lt : tiledM * blockSizeM < start tpSize := by
    by_contra hge
    push Not at hge
    have hcdiv_le : Routing.cdiv (start tpSize) blockSizeM ≤ tiledM := by
      unfold Routing.cdiv
      rw [Nat.div_le_iff_le_mul_add_pred hposBM, Nat.mul_comm blockSizeM tiledM]
      omega
    omega
  have hm_pad' : tiledM * blockSizeM + blockSizeM < 2 ^ 31 := by
    rwa [Nat.add_mul, Nat.one_mul] at hm_pad
  have hmStart_lt31 : tiledM * blockSizeM < 2 ^ 31 :=
    lt_of_le_of_lt (Nat.le_add_right _ _) hm_pad'
  have hmEnd_pos : 1 ≤ min (tiledM * blockSizeM + blockSizeM) (start tpSize) := by omega
  have hmEnd_lt : min (tiledM * blockSizeM + blockSizeM) (start tpSize) - 1 < start tpSize := by omega
  have hmEnd_lt31 : min (tiledM * blockSizeM + blockSizeM) (start tpSize) < 2 ^ 31 :=
    lt_of_le_of_lt (Nat.min_le_left _ _) hm_pad'
  have hgm_le : (if rank = 0 then 0 else accN (rank - 1)) ≤ start tpSize := by
    cases rank with
    | zero => simp
    | succ k =>
      simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel, hacc]
      exact hmono (k + 1) tpSize (Nat.le_of_lt hrank)
  have hgm_add : (if rank = 0 then 0 else accN (rank - 1)) + blockSizeM < 2 ^ 31 :=
    lt_of_le_of_lt (Nat.add_le_add_right hgm_le blockSizeM) hstart_add
  set gtm := Routing.cdiv (if rank = 0 then 0 else accN (rank - 1)) blockSizeM
  have hgtm_lt : gtm < 2 ^ 31 := by
    unfold gtm Routing.cdiv
    exact lt_of_le_of_lt (Nat.div_le_self _ _) (lt_of_le_of_lt (Nat.sub_le _ 1) hgm_add)
  have hgtm_sub_in : InInt32 ((gtm : Int) - 1) := by
    unfold InInt32 i32Min i32Max; omega
  have htp_sub_in : InInt32 ((tpSize : Int) - 1) := by
    unfold InInt32 i32Min i32Max; omega
  have hmEnd_sub_in : InInt32 (((min (tiledM * blockSizeM + blockSizeM) (start tpSize) : Nat) : Int) - 1) := by
    unfold InInt32 i32Min i32Max; omega
  have hsub_tp : i32Sub (tpSize : Int) 1 = ((tpSize - 1 : Nat) : Int) := by
    rw [i32Sub_eq htp_sub_in]; omega
  have hgm_eq : (if (rank : Int) = 0 then (0 : Int) else accI (i32Sub (rank : Int) 1).toNat) =
      ((if rank = 0 then 0 else accN (rank - 1) : Nat) : Int) := by
    cases rank with
    | zero => simp
    | succ k =>
      have hk_in : InInt32 (((k + 1 : Nat) : Int) - 1) := by unfold InInt32 i32Min i32Max; omega
      have hsub : i32Sub ((k + 1 : Nat) : Int) 1 = (k : Int) := by
        rw [i32Sub_eq hk_in]; omega
      simp only [Nat.cast_eq_zero, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, hsub,
        Int.toNat_natCast, Nat.add_sub_cancel]
      exact haccI k (Nat.lt_of_succ_lt hrank)
  have hcdiv_gm : i32Cdiv ((if rank = 0 then 0 else accN (rank - 1) : Nat) : Int) (blockSizeM : Int) =
      (gtm : Int) :=
    i32Cdiv_ofNat hposBM hgm_add
  have hmStart_eq : i32Mul (tiledM : Int) (blockSizeM : Int) = ((tiledM * blockSizeM : Nat) : Int) := by
    have hmul_cast : (tiledM : Int) * (blockSizeM : Int) = ((tiledM * blockSizeM : Nat) : Int) := by
      exact_mod_cast rfl
    rw [i32Mul_eq (hmul_cast.symm ▸ inInt32_ofNat hmStart_lt31), hmul_cast]
  have hmPlus_eq : i32Add ((tiledM * blockSizeM : Nat) : Int) (blockSizeM : Int) =
      ((tiledM * blockSizeM + blockSizeM : Nat) : Int) := by
    have hadd_cast : ((tiledM * blockSizeM : Nat) : Int) + (blockSizeM : Int) =
        ((tiledM * blockSizeM + blockSizeM : Nat) : Int) := by exact_mod_cast rfl
    rw [i32Add_eq (hadd_cast.symm ▸ inInt32_ofNat hm_pad'), hadd_cast]
  have hmEnd_eq : i32Sub (min ((tiledM * blockSizeM + blockSizeM : Nat) : Int) ((start tpSize : Nat) : Int)) 1 =
      ((min (tiledM * blockSizeM + blockSizeM) (start tpSize) - 1 : Nat) : Int) := by
    have hmin_cast : min ((tiledM * blockSizeM + blockSizeM : Nat) : Int) ((start tpSize : Nat) : Int) =
        ((min (tiledM * blockSizeM + blockSizeM) (start tpSize) : Nat) : Int) := by
      exact_mod_cast rfl
    rw [hmin_cast, i32Sub_eq hmEnd_sub_in]
    exact (Int.ofNat_sub hmEnd_pos).symm
  unfold getTileStageI32 getTileStage
  dsimp only
  rw [hsub_tp, Int.toNat_natCast, haccI (tpSize - 1) (Nat.sub_lt hposTP Nat.one_pos),
    hacc_last, hgm_eq, hcdiv_gm, hmStart_eq, hmPlus_eq, hmEnd_eq]
  rw [bisectRightI32_eq accI accN (tiledM * blockSizeM) tpSize htp_lt haccI]
  rw [bisectRightI32_eq accI accN (min (tiledM * blockSizeM + blockSizeM) (start tpSize) - 1) tpSize htp_lt haccI]
  have hsegE_lt : bisectRight accN (min (tiledM * blockSizeM + blockSizeM) (start tpSize) - 1) tpSize < tpSize :=
    (bisectRight_prefixSum start accN tpSize _ h0 hacc hmEnd_lt).1
  rw [segmentToStageI32_eq _ rank tpSize localTpSize hposL hdvd hsegE_lt hrank hhalf]
  rw [i32Sub_eq hgtm_sub_in, i32Mod_ofNat hgtm_lt]
  refine ⟨?_, rfl, rfl⟩
  have hne_iff : (((gtm % blockSizeM : Nat) : Int) ≠ 0) ↔ (gtm % blockSizeM ≠ 0) :=
    not_congr Int.ofNat_eq_zero
  by_cases hcond : (tiledM : Int) = (gtm : Int) - 1 ∧ gtm % blockSizeM ≠ 0
  · have hcond' : (tiledM : Int) = (gtm : Int) - 1 ∧ (((gtm % blockSizeM : Nat) : Int) ≠ 0) :=
      ⟨hcond.1, hne_iff.mpr hcond.2⟩
    rw [if_pos hcond', if_pos hcond]
  · have hcond' : ¬ ((tiledM : Int) = (gtm : Int) - 1 ∧ (((gtm % blockSizeM : Nat) : Int) ≠ 0)) :=
      fun ⟨h1, h2⟩ => hcond ⟨h1, hne_iff.mp h2⟩
    rw [if_neg hcond', if_neg hcond]

/-- **Part 2 exact `int32` agreement theorem**: under `Int32NoOverflow`, `runThreadblockSwizzleI32`
agrees identically with `runThreadblockSwizzle` on any `countBucket` histogram and any atomic
swizzle schedule `schedSwiz`. -/
theorem runThreadblockSwizzleI32_eq (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (histI : HistI32) (rank localTpSize ntilesNextPow2 : Nat) (stale : SwizzleStale)
    (schedSwiz : List (Fin (ntilesFrom cfg (countBucket cfg topkIds))))
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
    (hvalid : ValidTopkIds cfg topkIds)
    (hrank : rank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg topkIds ≤ ntilesNextPow2)
    (hSched : IsAtomicSchedule (ntilesFrom cfg (countBucket cfg topkIds)) schedSwiz)
    (hhist : ∀ r e, histI r e = (countBucket cfg topkIds r e : Int)) :
    let outI := runThreadblockSwizzleI32 cfg histI rank localTpSize ntilesNextPow2 stale
      (schedSwiz.map Fin.val)
    let outN := runThreadblockSwizzle cfg (countBucket cfg topkIds) rank localTpSize
      ntilesNextPow2 stale schedSwiz
    outI.expertIds = outN.expertIds ∧
    outI.tiledM = outN.tiledM ∧
    outI.segmentStart = outN.segmentStart ∧
    outI.segmentEnd = outN.segmentEnd ∧
    outI.ntiles = (outN.ntiles : Int) := by
  obtain ⟨hbyE, -, -, hrankAcc, -⟩ := middlePhaseI32_eq cfg topkIds histI hno hvalid hhist
  have htilesE : ∀ e, ntilesByExpertFromI32 cfg histI e = (padTilesExpert cfg topkIds e : Int) := by
    intro e
    unfold ntilesByExpertFromI32 padTilesExpert
    rw [hbyE e, wrapI32_ofNat hno.tileSizeM_lt,
      i32Cdiv_ofNat cfg.posTile (hno.countExpert_add_tile_lt topkIds e)]
  have haccTilesI : ∀ e < cfg.numExperts,
      ntilesByExpertAccFromI32 cfg histI e = (ntilesByExpertAccFrom cfg (countBucket cfg topkIds) e : Int) := by
    intro e he
    unfold ntilesByExpertAccFromI32
    rw [ntilesByExpertAccFrom_countBucket]
    have hsum : ∑ e' ∈ Finset.range (e + 1), padTilesExpert cfg topkIds e' < 2 ^ 31 :=
      lt_of_le_of_lt (expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt he)) (hno.ntilesPad_lt hvalid)
    exact (i32RangeSum_eq_nat _ _ (e + 1) (fun e' _ => htilesE e') hsum).2
  have hntI : ntilesFromI32 cfg histI = (ntilesPad cfg topkIds : Int) := by
    unfold ntilesFromI32 ntilesPad
    exact (i32RangeSum_eq_nat _ _ cfg.numExperts (fun e' _ => htilesE e') (hno.ntilesPad_lt hvalid)).2
  have hntN : ntilesFrom cfg (countBucket cfg topkIds) = ntilesPad cfg topkIds :=
    ntilesFrom_countBucket cfg topkIds
  unfold runThreadblockSwizzleI32 runThreadblockSwizzle runThreadblockSwizzleWithInit
  dsimp only
  rw [hntI]
  set nt := ntilesPad cfg topkIds
  have hnt_lt : nt < 2 ^ 31 := hno.ntilesPad_lt hvalid
  have hrank_lt : rank < 2 ^ 31 := lt_trans hrank hno.tpSize_lt
  rw [wrapI32_ofNat hrank_lt, wrapI32_ofNat hno.tpSize_lt,
    wrapI32_ofNat (hno.localTpSize_lt hdvd), wrapI32_ofNat hno.tileSizeM_lt]
  -- Active lanes match identically (`schedSwiz.map Fin.val`).
  have hactI : (schedSwiz.map Fin.val).filter
      (fun (u : Nat) => decide (wrapI32 (u : Int) < (nt : Int) ∧ u < ntilesNextPow2)) =
      schedSwiz.map Fin.val := by
    apply List.filter_eq_self.mpr
    intro u hu
    obtain ⟨f, _, rfl⟩ := List.mem_map.mp hu
    have hf_lt : f.val < nt := hntN ▸ f.isLt
    rw [wrapI32_ofNat (lt_trans hf_lt hnt_lt)]
    exact decide_eq_true ⟨Int.ofNat_lt.mpr hf_lt, lt_of_lt_of_le hf_lt hpow2⟩
  have hactN : (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2)) =
      schedSwiz.map Fin.val := by
    apply List.filter_eq_self.mpr
    intro u hu
    obtain ⟨f, _, rfl⟩ := List.mem_map.mp hu
    exact decide_eq_true (lt_of_lt_of_le (hntN ▸ f.isLt) hpow2)
  rw [hactI, hactN]
  set activeLanes := schedSwiz.map Fin.val
  have hact_nodup : activeLanes.Nodup := hSched.1.map Fin.val_injective
  have hact_mem : ∀ u, u ∈ activeLanes ↔ u < nt := by
    intro u
    constructor
    · intro hu; obtain ⟨f, _, rfl⟩ := List.mem_map.mp hu; exact hntN ▸ f.isLt
    · intro hu; exact List.mem_map.mpr ⟨⟨u, hntN.symm ▸ hu⟩, hSched.2 _, rfl⟩
  -- Pointwise agreement of bisect and getTileStage for all `u < nt`.
  set accTilesI := ntilesByExpertAccFromI32 cfg histI
  set accTilesN := ntilesByExpertAccFrom cfg (countBucket cfg topkIds)
  set accRankI := ntokensByExpertByRankAccFromI32 histI
  set accRankN := ntokensByExpertByRankAccFrom (countBucket cfg topkIds)
  set bisectI : Nat → Int × Int × Int := fun u => bisectRightWithOffsetI32 accTilesI (wrapI32 (u : Int)) cfg.numExperts
  set bisectN : Nat → Nat × Nat × Nat := fun u => bisectRightWithOffset accTilesN u cfg.numExperts
  have hbisect_eq : ∀ u < nt,
      (bisectI u).1 = ((bisectN u).1 : Int) ∧
      (bisectI u).2.1 = ((bisectN u).2.1 : Int) ∧
      (bisectI u).2.2 = ((bisectN u).2.2 : Int) ∧
      (bisectN u).1 < cfg.numExperts ∧
      (bisectN u).2.1 = expertTileStart cfg topkIds (bisectN u).1 ∧
      (bisectN u).2.2 < padTilesExpert cfg topkIds (bisectN u).1 := by
    intro u hu
    have h0 : expertTileStart cfg topkIds 0 = 0 := by simp [expertTileStart]
    have hacc : ∀ i, accTilesN i = expertTileStart cfg topkIds (i + 1) :=
      ntilesByExpertAccFrom_countBucket cfg topkIds
    have hstartN : expertTileStart cfg topkIds cfg.numExperts = nt := rfl
    have hbe := bisectRightWithOffsetI32_eq accTilesI accTilesN (expertTileStart cfg topkIds)
      u cfg.numExperts hno.numExperts_lt (lt_trans hu hnt_lt) h0 hacc (hstartN.symm ▸ hu) haccTilesI
    have hspec := bisectRightWithOffset_prefixSum (expertTileStart cfg topkIds) accTilesN
      cfg.numExperts u h0 hacc (hstartN.symm ▸ hu)
    dsimp only at hbe hspec
    have hsucc := expertTileStart_succ cfg topkIds (bisectN u).1
    refine ⟨by change (bisectRightWithOffsetI32 accTilesI (wrapI32 (u : Int)) cfg.numExperts).1 = _; rw [wrapI32_ofNat (lt_trans hu hnt_lt)]; exact hbe.1,
      by change (bisectRightWithOffsetI32 accTilesI (wrapI32 (u : Int)) cfg.numExperts).2.1 = _; rw [wrapI32_ofNat (lt_trans hu hnt_lt)]; exact hbe.2.1,
      by change (bisectRightWithOffsetI32 accTilesI (wrapI32 (u : Int)) cfg.numExperts).2.2 = _; rw [wrapI32_ofNat (lt_trans hu hnt_lt)]; exact hbe.2.2,
      hspec.1, hspec.2.1, ?_⟩
    have hlo : expertTileStart cfg topkIds (bisectN u).1 ≤ u := hspec.2.2.1
    have hhi : u < expertTileStart cfg topkIds ((bisectN u).1 + 1) := hspec.2.2.2.1
    have hrem : (bisectN u).2.2 = u - expertTileStart cfg topkIds (bisectN u).1 := hspec.2.2.2.2
    rw [hsucc] at hhi
    omega
  set expertI : Nat → Int := fun u => (bisectI u).1
  set expertN : Nat → Nat := fun u => (bisectN u).1
  set offByExpI : Nat → Int := fun u => (bisectI u).2.1
  set offByExpN : Nat → Nat := fun u => (bisectN u).2.1
  set offInExpI : Nat → Int := fun u => (bisectI u).2.2
  set offInExpN : Nat → Nat := fun u => (bisectN u).2.2
  set stageTriI : Nat → Int × Int × Int := fun u => getTileStageI32 (offInExpI u) (rank : Int) (cfg.tpSize : Int)
    (localTpSize : Int) (cfg.tileSizeM : Int) cfg.tpSize (accRankI (expertI u).toNat)
  set stageTriN : Nat → Nat × Nat × Nat := fun u => getTileStage (offInExpN u) rank cfg.tpSize localTpSize cfg.tileSizeM
    (accRankN (expertN u))
  have hstage_eq : ∀ u < nt,
      (stageTriI u).1 = ((stageTriN u).1 : Int) ∧
      (stageTriI u).2.1 = ((stageTriN u).2.1 : Int) ∧
      (stageTriI u).2.2 = ((stageTriN u).2.2 : Int) ∧
      (stageTriN u).1 < cfg.tpSize := by
    intro u hu
    obtain ⟨heqE, -, heqIn, heLt, -, hoffLt⟩ := hbisect_eq u hu
    have h0 : rankStart cfg topkIds (expertN u) 0 = 0 := by simp [rankStart]
    have hacc : ∀ r, accRankN (expertN u) r = rankStart cfg topkIds (expertN u) (r + 1) := by
      intro r
      change ntokensByExpertByRankAccFrom (countBucket cfg topkIds) (expertN u) r = _
      rw [ntokensByExpertByRankAccFrom_countBucket]; rfl
    have hmono : ∀ r₁ r₂, r₁ ≤ r₂ →
        rankStart cfg topkIds (expertN u) r₁ ≤ rankStart cfg topkIds (expertN u) r₂ :=
      fun _ _ hle => rankStart_mono cfg topkIds (expertN u) hle
    have haccI' : ∀ r < cfg.tpSize, accRankI (expertN u) r = (accRankN (expertN u) r : Int) := by
      intro r hr
      change ntokensByExpertByRankAccFromI32 histI (expertN u) r =
        (ntokensByExpertByRankAccFrom (countBucket cfg topkIds) (expertN u) r : Int)
      rw [ntokensByExpertByRankAccFrom_countBucket]
      exact hrankAcc (expertN u) r hr
    have hstart_add : rankStart cfg topkIds (expertN u) cfg.tpSize + cfg.tileSizeM < 2 ^ 31 := by
      rw [rankStart_tpSize]; exact hno.countExpert_add_tile_lt topkIds (expertN u)
    have hm_pad : (offInExpN u + 1) * cfg.tileSizeM < 2 ^ 31 := by
      have h1 : (offInExpN u + 1) * cfg.tileSizeM ≤ padCountExpert cfg topkIds (expertN u) :=
        Nat.mul_le_mul_right cfg.tileSizeM hoffLt
      have h2 : padCountExpert cfg topkIds (expertN u) ≤ mPad cfg topkIds := by
        unfold mPad
        exact Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr heLt)
      exact lt_of_le_of_lt (le_trans h1 h2) (hno.mPad_lt hvalid)
    have htiled : offInExpN u < Routing.cdiv (rankStart cfg topkIds (expertN u) cfg.tpSize) cfg.tileSizeM := by
      rw [rankStart_tpSize]; exact hoffLt
    have hgt := getTileStageI32_eq (offInExpN u) rank cfg.tpSize localTpSize cfg.tileSizeM
      (rankStart cfg topkIds (expertN u)) (accRankN (expertN u)) (accRankI (expertN u))
      hposL hdvd hrank cfg.posTile hno.tpSize_half_le hno.tileSizeM_lt hstart_add hm_pad
      h0 hacc hmono haccI' htiled
    have hgb := getTileStage_bounds (offInExpN u) rank cfg.tpSize localTpSize cfg.tileSizeM
      (rankStart cfg topkIds (expertN u)) (accRankN (expertN u))
      hposL hdvd hrank cfg.posTile h0 hacc htiled
    have htri : stageTriI u = getTileStageI32 (offInExpN u : Int) (rank : Int) (cfg.tpSize : Int)
        (localTpSize : Int) (cfg.tileSizeM : Int) cfg.tpSize (accRankI (expertN u)) := by
      change getTileStageI32 (bisectI u).2.2 _ _ _ _ _ (accRankI (bisectI u).1.toNat) = _
      rw [heqIn, heqE, Int.toNat_natCast]
    rw [htri]
    exact ⟨hgt.1, hgt.2.1, hgt.2.2, hgb.1⟩
  set stageI : Nat → Int := fun u => (stageTriI u).1
  set stageN : Nat → Nat := fun u => (stageTriN u).1
  set segStartI : Nat → Int := fun u => (stageTriI u).2.1
  set segStartN : Nat → Nat := fun u => (stageTriN u).2.1
  set segEndI : Nat → Int := fun u => (stageTriI u).2.2
  set segEndN : Nat → Nat := fun u => (stageTriN u).2.2
  -- Phase C stage histogram agreement along any prefix of `activeLanes`.
  have hphaseC : ∀ (l : List Nat), l.Nodup → (∀ u ∈ l, u < nt) →
      let rI := runStageHistPhaseI32 expertI stageI (fun _ _ => 0) l
      let rN := runStageHistPhase expertN stageN (fun _ _ => 0) l
      (∀ e s, rI.1 e s = (rN.1 e s : Int)) ∧
      (∀ u ∈ l, rI.2 u = (rN.2 u : Int)) ∧
      (∀ e s, rN.1 e s ≤ l.length) := by
    intro l
    induction l using List.reverseRecOn with
    | nil => intro _ _; exact ⟨fun _ _ => rfl, fun _ h => by simp at h, fun _ _ => Nat.zero_le _⟩
    | append_singleton l u ih =>
      intro hnd hmem
      have hnd_l : l.Nodup := (List.nodup_append.mp hnd).1
      have hmem_l : ∀ x ∈ l, x < nt := fun x hx => hmem x (List.mem_append_left _ hx)
      have hu_lt : u < nt := hmem u (List.mem_append_right _ (List.mem_singleton.mpr rfl))
      obtain ⟨hcnt, hoff, hlen⟩ := ih hnd_l hmem_l
      have hstepI : runStageHistPhaseI32 expertI stageI (fun _ _ => 0) (l ++ [u]) =
          stageHistStepI32 expertI stageI (runStageHistPhaseI32 expertI stageI (fun _ _ => 0) l) u := by
        unfold runStageHistPhaseI32; rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      have hstepN : runStageHistPhase expertN stageN (fun _ _ => 0) (l ++ [u]) =
          stageHistStep expertN stageN (runStageHistPhase expertN stageN (fun _ _ => 0) l) u := by
        unfold runStageHistPhase; rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      dsimp only
      rw [hstepI, hstepN]
      have hlen_lt : (l ++ [u]).length ≤ nt := by
        have hsub : (l ++ [u]).toFinset ⊆ Finset.range nt := by
          intro x hx
          exact Finset.mem_range.mpr (hmem x (List.mem_toFinset.mp hx))
        calc (l ++ [u]).length = (l ++ [u]).toFinset.card := (List.toFinset_card_of_nodup hnd).symm
          _ ≤ (Finset.range nt).card := Finset.card_le_card hsub
          _ = nt := Finset.card_range nt
      have heqE : expertI u = (expertN u : Int) := (hbisect_eq u hu_lt).1
      have heqS : stageI u = (stageN u : Int) := (hstage_eq u hu_lt).1
      refine ⟨?_, ?_, ?_⟩
      · intro e s
        unfold stageHistStepI32 stageHistStep
        dsimp only
        rw [heqE, heqS]
        simp only [Int.ofNat_inj]
        by_cases h : e = expertN u ∧ s = stageN u
        · rw [if_pos h, if_pos h, hcnt e s]
          have hb := hlen e s
          rw [List.length_append, List.length_singleton] at hlen_lt
          rw [i32Add_eq (by unfold InInt32 i32Min i32Max; omega)]
          exact_mod_cast rfl
        · rw [if_neg h, if_neg h, hcnt e s]
      · intro x hx
        unfold stageHistStepI32 stageHistStep
        dsimp only
        rw [heqE, heqS, Int.toNat_natCast, Int.toNat_natCast]
        by_cases hxu : x = u
        · rw [if_pos hxu, if_pos hxu, hcnt]
        · rw [if_neg hxu, if_neg hxu]
          rcases List.mem_append.mp hx with hxl | hxe
          · exact hoff x hxl
          · simp only [List.mem_singleton] at hxe; exact absurd hxe hxu
      · intro e s
        unfold stageHistStep; dsimp only
        have hb := hlen e s
        rw [List.length_append, List.length_singleton]
        split_ifs <;> omega
  obtain ⟨hcntC, hoffC, hlenC⟩ := hphaseC activeLanes hact_nodup (fun u hu => (hact_mem u).mp hu)
  set stageCntI := (runStageHistPhaseI32 expertI stageI (fun _ _ => 0) activeLanes).1
  set offInStageI := (runStageHistPhaseI32 expertI stageI (fun _ _ => 0) activeLanes).2
  set stageCntN := (runStageHistPhase expertN stageN (fun _ _ => 0) activeLanes).1
  set offInStageN := (runStageHistPhase expertN stageN (fun _ _ => 0) activeLanes).2
  -- Shared count-by-filter lemma for `runStageHistPhase`.
  have hcnt_filter : ∀ (l : List Nat) (e s : Nat),
      (runStageHistPhase expertN stageN (fun _ _ => 0) l).1 e s =
        (l.filter (fun u => decide (expertN u = e ∧ stageN u = s))).length := by
    intro l e s
    induction l using List.reverseRecOn with
    | nil => simp [runStageHistPhase]
    | append_singleton l a ih =>
      unfold runStageHistPhase at ih ⊢
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil, List.filter_append, List.length_append]
      change (if e = expertN a ∧ s = stageN a
        then (l.foldl (stageHistStep expertN stageN) (fun _ _ => 0, fun _ => 0)).1 e s + 1
        else (l.foldl (stageHistStep expertN stageN) (fun _ _ => 0, fun _ => 0)).1 e s) = _
      by_cases h : e = expertN a ∧ s = stageN a
      · have h' : expertN a = e ∧ stageN a = s := ⟨h.1.symm, h.2.symm⟩
        rw [if_pos h, ih]; simp [h']
      · have h' : ¬ (expertN a = e ∧ stageN a = s) := fun ⟨h1, h2⟩ => h ⟨h1.symm, h2.symm⟩
        rw [if_neg h, ih]; simp [h']
  -- Sum of `stageCntN e s` over all `s < tpSize` is at most `activeLanes.length = nt < 2^31`!
  have hsum_stage_le : ∀ e, ∑ s ∈ Finset.range cfg.tpSize, stageCntN e s ≤ nt := by
    intro e
    have hcard_le : ∑ s ∈ Finset.range cfg.tpSize, stageCntN e s ≤
        (activeLanes.toFinset).card := by
      have hrewrite : ∑ s ∈ Finset.range cfg.tpSize, stageCntN e s =
          ∑ s ∈ Finset.range cfg.tpSize,
            (activeLanes.filter (fun u => decide (expertN u = e ∧ stageN u = s))).toFinset.card := by
        apply Finset.sum_congr rfl
        intro s _
        change (runStageHistPhase expertN stageN (fun _ _ => 0) activeLanes).1 e s = _
        rw [hcnt_filter, ← List.toFinset_card_of_nodup (hact_nodup.filter _)]
      rw [hrewrite, ← Finset.card_biUnion]
      · apply Finset.card_le_card
        intro u hu
        simp only [Finset.mem_biUnion, List.mem_toFinset, List.mem_filter] at hu
        rcases hu with ⟨_, _, hmem, _⟩
        exact List.mem_toFinset.mpr hmem
      · intro s₁ _ s₂ _ hne
        show Disjoint _ _
        rw [Finset.disjoint_left]
        intro u h1 h2
        simp only [List.mem_toFinset, List.mem_filter, decide_eq_true_eq] at h1 h2
        exact hne (h1.2.2.symm.trans h2.2.2)
    have hfin_le : activeLanes.toFinset.card ≤ nt := by
      have hsub : activeLanes.toFinset ⊆ Finset.range nt := by
        intro u hu; exact Finset.mem_range.mpr ((hact_mem u).mp (List.mem_toFinset.mp hu))
      calc activeLanes.toFinset.card ≤ (Finset.range nt).card := Finset.card_le_card hsub
        _ = nt := Finset.card_range nt
    exact le_trans hcard_le hfin_le
  -- Bound `offInExpertByStageFrom stageCntN (expertN u) (stageN u) + offInStageN u` and `dst`.
  have hoff_lt_cnt : ∀ u ∈ activeLanes, offInStageN u < stageCntN (expertN u) (stageN u) := by
    have hrec : ∀ (l : List Nat), l.Nodup →
        ∀ u ∈ l, (runStageHistPhase expertN stageN (fun _ _ => 0) l).2 u <
          (runStageHistPhase expertN stageN (fun _ _ => 0) l).1 (expertN u) (stageN u) := by
      intro l
      induction l using List.reverseRecOn with
      | nil => intro _ _ h; simp at h
      | append_singleton l a ih =>
        intro hnd x hx
        have hnd_l : l.Nodup := (List.nodup_append.mp hnd).1
        have ha_nmem : a ∉ l := fun hm =>
          (List.nodup_append.mp hnd).2.2 a hm a (List.mem_singleton.mpr rfl) rfl
        unfold runStageHistPhase
        rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
        set prev := l.foldl (stageHistStep expertN stageN) (fun _ _ => 0, fun _ => 0)
        change (if x = a then prev.1 (expertN a) (stageN a) else prev.2 x) <
          (if expertN x = expertN a ∧ stageN x = stageN a
            then prev.1 (expertN x) (stageN x) + 1 else prev.1 (expertN x) (stageN x))
        rcases List.mem_append.mp hx with hxl | hxa
        · have hne : x ≠ a := fun h => ha_nmem (h ▸ hxl)
          rw [if_neg hne]
          have hlt : prev.2 x < prev.1 (expertN x) (stageN x) := ih hnd_l x hxl
          split_ifs <;> omega
        · simp only [List.mem_singleton] at hxa; subst hxa
          simp
    exact hrec activeLanes hact_nodup
  -- Phase D and E destination agreement for every `u ∈ activeLanes`.
  have hdst_eq : ∀ u ∈ activeLanes,
      i32Add (i32Add (offByExpI u)
        (offInExpertByStageFromI32 stageCntI (expertI u).toNat (stageI u)))
        (offInStageI u) =
      ((offByExpN u + offInExpertByStageFrom stageCntN (expertN u) (stageN u) + offInStageN u : Nat) : Int) := by
    intro u hu
    have hu_lt : u < nt := (hact_mem u).mp hu
    obtain ⟨heqE, heqOff, -, heLt, hoffStart, -⟩ := hbisect_eq u hu_lt
    obtain ⟨heqS, -, -, hsLt⟩ := hstage_eq u hu_lt
    have hoffStage_eq : offInExpertByStageFromI32 stageCntI (expertI u).toNat (stageI u) =
        (offInExpertByStageFrom stageCntN (expertN u) (stageN u) : Int) := by
      have heqE' : expertI u = (expertN u : Int) := heqE
      have heqS' : stageI u = (stageN u : Int) := heqS
      rw [heqE', Int.toNat_natCast, heqS']
      unfold offInExpertByStageFromI32 offInExpertByStageFrom ntilesByExpertByStageAccFromI32
        ntilesByExpertByStageAccFrom
      have hsLt' : stageN u < cfg.tpSize := hsLt
      cases hsz : stageN u with
      | zero => simp
      | succ k =>
        have hk_lt : k + 1 < 2 ^ 31 := lt_trans (hsz ▸ hsLt') hno.tpSize_lt
        have hsub : i32Sub ((k + 1 : Nat) : Int) 1 = (k : Int) := by
          rw [i32Sub_eq (inInt32_sub_one_succ hk_lt)]; exact Int.add_sub_cancel (k : Int) 1
        simp only [Nat.cast_eq_zero, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, hsub,
          Int.toNat_natCast, Nat.add_sub_cancel]
        have hsum_k : ∑ s' ∈ Finset.range (k + 1), stageCntN (expertN u) s' < 2 ^ 31 := by
          have hk_le_tp : k + 1 ≤ cfg.tpSize := Nat.le_of_lt (hsz ▸ hsLt')
          have hle : ∑ s' ∈ Finset.range (k + 1), stageCntN (expertN u) s' ≤
              ∑ s' ∈ Finset.range cfg.tpSize, stageCntN (expertN u) s' :=
            Finset.sum_le_sum_of_subset (Finset.range_mono hk_le_tp)
          exact lt_of_le_of_lt (le_trans hle (hsum_stage_le (expertN u))) hnt_lt
        exact (i32RangeSum_eq_nat _ _ (k + 1) (fun s' _ => hcntC (expertN u) s') hsum_k).2
    -- Prove `offByExpN u + offInExpertByStageFrom + offInStageN < nt < 2^31`!
    have hsum_exact : ∑ s' ∈ Finset.range cfg.tpSize, stageCntN (expertN u) s' ≤
        padTilesExpert cfg topkIds (expertN u) := by
      have hrewrite : ∑ s ∈ Finset.range cfg.tpSize, stageCntN (expertN u) s =
          ∑ s ∈ Finset.range cfg.tpSize,
            (activeLanes.filter (fun x => decide (expertN x = expertN u ∧ stageN x = s))).toFinset.card := by
        apply Finset.sum_congr rfl
        intro s _
        change (runStageHistPhase expertN stageN (fun _ _ => 0) activeLanes).1 (expertN u) s = _
        rw [hcnt_filter, ← List.toFinset_card_of_nodup (hact_nodup.filter _)]
      rw [hrewrite, ← Finset.card_biUnion]
      · have hsub : (Finset.range cfg.tpSize).biUnion
            (fun s => (activeLanes.filter (fun x => decide (expertN x = expertN u ∧ stageN x = s))).toFinset) ⊆
            Finset.Ico (expertTileStart cfg topkIds (expertN u))
              (expertTileStart cfg topkIds (expertN u + 1)) := by
          intro x hx
          simp only [Finset.mem_biUnion, List.mem_toFinset, List.mem_filter, decide_eq_true_eq] at hx
          rcases hx with ⟨_, _, hxmem, hxe, _⟩
          have hx_lt : x < nt := (hact_mem x).mp hxmem
          have h0 : expertTileStart cfg topkIds 0 = 0 := by simp [expertTileStart]
          have hacc : ∀ i, accTilesN i = expertTileStart cfg topkIds (i + 1) :=
            ntilesByExpertAccFrom_countBucket cfg topkIds
          have hsp := bisectRightWithOffset_prefixSum (expertTileStart cfg topkIds) accTilesN
            cfg.numExperts x h0 hacc hx_lt
          dsimp only at hsp
          have hlo : expertTileStart cfg topkIds (expertN u) ≤ x := hxe ▸ hsp.2.2.1
          have hhi : x < expertTileStart cfg topkIds (expertN u + 1) := hxe ▸ hsp.2.2.2.1
          exact Finset.mem_Ico.mpr ⟨hlo, hhi⟩
        calc _ ≤ (Finset.Ico (expertTileStart cfg topkIds (expertN u))
              (expertTileStart cfg topkIds (expertN u + 1))).card := Finset.card_le_card hsub
          _ = expertTileStart cfg topkIds (expertN u + 1) - expertTileStart cfg topkIds (expertN u) :=
            Nat.card_Ico _ _
          _ = padTilesExpert cfg topkIds (expertN u) := by
            rw [expertTileStart_succ]; omega
      · intro s₁ _ s₂ _ hne
        show Disjoint _ _
        rw [Finset.disjoint_left]
        intro x h1 h2
        simp only [List.mem_toFinset, List.mem_filter, decide_eq_true_eq] at h1 h2
        exact hne (h1.2.2.symm.trans h2.2.2)
    have hwi : offInExpertByStageFrom stageCntN (expertN u) (stageN u) + offInStageN u <
        padTilesExpert cfg topkIds (expertN u) := by
      have hk := hoff_lt_cnt u hu
      rw [offInExpertByStageFrom_eq_sum]
      have hle : ∑ s' ∈ Finset.range (stageN u + 1), stageCntN (expertN u) s' ≤
          ∑ s' ∈ Finset.range cfg.tpSize, stageCntN (expertN u) s' :=
        Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_of_lt hsLt))
      rw [Finset.sum_range_succ] at hle
      omega
    have hdst_lt : offByExpN u + offInExpertByStageFrom stageCntN (expertN u) (stageN u) + offInStageN u < 2 ^ 31 := by
      have hmono : expertTileStart cfg topkIds (expertN u + 1) ≤ nt :=
        expertTileStart_mono cfg topkIds (Nat.succ_le_of_lt heLt)
      rw [expertTileStart_succ] at hmono
      have hoffStart' : offByExpN u = expertTileStart cfg topkIds (expertN u) := hoffStart
      rw [hoffStart']
      omega
    have hoff_eq' : offByExpI u = (offByExpN u : Int) := heqOff
    rw [hoff_eq', hoffStage_eq, hoffC u hu]
    set a := offByExpN u
    set b := offInExpertByStageFrom stageCntN (expertN u) (stageN u)
    set c := offInStageN u
    have hab : a + b < 2 ^ 31 := Nat.lt_of_le_of_lt (Nat.le_add_right _ c) hdst_lt
    have hin1 : InInt32 ((a : Int) + (b : Int)) := by
      have : (a : Int) + (b : Int) = ((a + b : Nat) : Int) := by exact_mod_cast rfl
      rw [this]; exact inInt32_ofNat hab
    have hinner : i32Add (a : Int) (b : Int) = ((a + b : Nat) : Int) := by
      rw [i32Add_eq hin1]; exact_mod_cast rfl
    rw [hinner]
    have hin2 : InInt32 (((a + b : Nat) : Int) + (c : Int)) := by
      have : ((a + b : Nat) : Int) + (c : Int) = ((a + b + c : Nat) : Int) := by exact_mod_cast rfl
      rw [this]; exact inInt32_ofNat hdst_lt
    rw [i32Add_eq hin2]
    exact_mod_cast rfl
  -- Phase E scatter agreement along `activeLanes`.
  set dstI : Nat → Int := fun u => i32Add (i32Add (offByExpI u)
    (offInExpertByStageFromI32 stageCntI (expertI u).toNat (stageI u))) (offInStageI u)
  set dstN : Nat → Nat := fun u => offByExpN u + offInExpertByStageFrom stageCntN (expertN u) (stageN u) + offInStageN u
  have hscatter : ∀ (l : List Nat), (∀ u ∈ l, u ∈ activeLanes) →
      let oI := scatterSwizzleOutputsI32 expertI segStartI segEndI dstI stale (nt : Int) l
      let oN := scatterSwizzleOutputs expertN segStartN segEndN dstN stale
        (ntilesFrom cfg (countBucket cfg topkIds)) l
      oI.expertIds = oN.expertIds ∧ oI.tiledM = oN.tiledM ∧
      oI.segmentStart = oN.segmentStart ∧ oI.segmentEnd = oN.segmentEnd ∧
      oI.ntiles = (oN.ntiles : Int) := by
    intro l
    induction l using List.reverseRecOn with
    | nil => intro _; exact ⟨rfl, rfl, rfl, rfl, by change (nt : Int) = (ntilesFrom cfg (countBucket cfg topkIds) : Int); rw [hntN]⟩
    | append_singleton l u ih =>
      intro hsub
      have hu_mem : u ∈ activeLanes := hsub u (List.mem_append_right _ (List.mem_singleton.mpr rfl))
      have hu_lt : u < nt := (hact_mem u).mp hu_mem
      obtain ⟨hE, hT, hSS, hSE, hNT⟩ := ih (fun x hx => hsub x (List.mem_append_left _ hx))
      dsimp only
      unfold scatterSwizzleOutputsI32 scatterSwizzleOutputs at hE hT hSS hSE hNT ⊢
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil,
        List.foldl_append, List.foldl_cons, List.foldl_nil]
      dsimp only
      have hdeq : dstI u = (dstN u : Int) := hdst_eq u hu_mem
      have heeq : expertI u = (expertN u : Int) := (hbisect_eq u hu_lt).1
      have hsseq : segStartI u = (segStartN u : Int) := (hstage_eq u hu_lt).2.1
      have hseeq : segEndI u = (segEndN u : Int) := (hstage_eq u hu_lt).2.2.1
      have hweq : wrapI32 (u : Int) = (u : Int) := wrapI32_ofNat (lt_trans hu_lt hnt_lt)
      refine ⟨?_, ?_, ?_, ?_, hNT⟩
      · funext p; rw [hdeq, heeq, hE]; simp only [Int.ofNat_inj]
      · funext p; rw [hdeq, hweq, hT]; simp only [Int.ofNat_inj]
      · funext p; rw [hdeq, hsseq, hSS]; simp only [Int.ofNat_inj]
      · funext p; rw [hdeq, hseeq, hSE]; simp only [Int.ofNat_inj]
  exact hscatter activeLanes (fun _ h => h)

#axiomsClean bisectRightI32_eq
#axiomsClean segmentToStageI32_eq
#axiomsClean getTileStageI32_eq
#axiomsClean runThreadblockSwizzleI32_eq

/--
info: Trust assumptions used by runThreadblockSwizzleI32_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions runThreadblockSwizzleI32_eq

/-! ## Section 5: Composed `int32` agreement, `RoutingTables` discharge, and consumer composition -/

/-- **Composed Part 1 + Part 2 `int32` exact agreement theorem**: under `Int32NoOverflow`,
`runRoutingAndSwizzleI32` agrees identically with `runRoutingAndSwizzle`. -/
theorem runRoutingAndSwizzleI32_eq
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
    let resN := runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter schedSwiz
    resI.1 = resN.1 ∧
    resI.2.expertIds = resN.2.expertIds ∧
    resI.2.tiledM = resN.2.tiledM ∧
    resI.2.segmentStart = resN.2.segmentStart ∧
    resI.2.segmentEnd = resN.2.segmentEnd ∧
    resI.2.ntiles = (resN.2.ntiles : Int) := by
  obtain ⟨hcntI, -, hsortedI⟩ :=
    runCalcSortedGatherIndexI32_eq cfg topkIds staleSorted schedHist schedScatter
      hno hvalid hHist hScatter
  obtain ⟨hcntN, -, -⟩ :=
    calcSortedGatherIndex_order_independent cfg topkIds staleSorted schedHist schedScatter
      hvalid hHist hScatter
  have hhistN_eq : (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1 =
      countBucket cfg topkIds := funext fun r => funext fun e => hcntN r e
  have hhistI_eq : ∀ r e,
      (runCalcSortedGatherIndexI32 cfg topkIds staleSorted schedHist schedScatter).1 r e =
        (countBucket cfg topkIds r e : Int) := by
    intro r e
    rw [hcntI r e, hcntN r e]
  unfold runRoutingAndSwizzleI32 runRoutingAndSwizzle
  dsimp only
  refine ⟨hsortedI, ?_⟩
  generalize h1 : (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1 = hist at *
  subst hhistN_eq
  exact runThreadblockSwizzleI32_eq cfg topkIds _ rank localTpSize ntilesNextPow2 staleSwiz
    schedSwiz hno hvalid hrank hposL hdvd hpow2 hSwiz hhistI_eq

/-- **Headline `int32` `RoutingTables` discharge**: under `Int32NoOverflow`, the explicit signed
32-bit two's-complement models of `calc_sorted_gather_index_kernel` and
`threadblock_swizzle_ag_moe_kernel` discharge D6's `RoutingTables` with `ntiles = ntilesPad`
and zero trust assumptions (`#print_trust_assumptions`: `none`). -/
theorem routing_swizzle_i32_discharges_routingTables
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
    InInt32 resI.2.ntiles ∧
    RoutingTables cfg.M cfg.tileSizeM resI.2.ntiles.toNat cfg.numBlockM
      resI.2.tiledM resI.1 resI.2.expertIds topkIds := by
  obtain ⟨hsorted, hexp, htiled, -, -, hntI⟩ :=
    runRoutingAndSwizzleI32_eq cfg topkIds staleSorted staleSwiz rank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwiz hno hvalid hrank hposL hdvd hpow2 hHist hScatter hSwiz
  obtain ⟨hntN, hrtN⟩ :=
    routing_swizzle_discharges_routingTables cfg topkIds staleSorted staleSwiz rank localTpSize
      ntilesNextPow2 schedHist schedScatter schedSwiz hvalid hrank hposL hdvd hpow2 hHist hScatter hSwiz
  dsimp only
  rw [hsorted, hexp, htiled, hntI, Int.toNat_natCast]
  refine ⟨by rw [hntN], by rw [hntN]; exact inInt32_ofNat (hno.ntilesPad_lt hvalid), hrtN⟩

/-- **Whole-launch composition from `int32` routing + swizzle models into signed
`Consumer.consumer_launch`**: sits **beside** signed `Consumer.consumer_launch`, carrying
`Int32NoOverflow` and ONLY A20 `d6_fixed_allgather_gathered`. -/
theorem routing_swizzle_i32_to_consumer_launch (σ₀ : DistState) (rank : Rank)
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
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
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
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).1)
    (htiled_mem : tbl (σ₀.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.tiledM)
    (hexperts_mem : tbl (σ₀.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.expertIds)
    (hntp_mem : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 =
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.ntiles)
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
  obtain ⟨hsorted, hexp, htiled, -, -, hntI⟩ :=
    runRoutingAndSwizzleI32_eq cfg topkIds staleSorted staleSwiz swizRank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwiz hno hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
  rw [hsorted] at hsorted_mem
  rw [htiled] at htiled_mem
  rw [hexp] at hexperts_mem
  rw [hntI] at hntp_mem
  exact routing_swizzle_to_consumer_launch σ₀ rank cfg K bk posBk a b c sorted experts tiled ntiles
    BN G N sam sak sbe sbk sbn scm scn topkIds staleSorted staleSwiz swizRank localTpSize
    ntilesNextPow2 schedHist schedScatter schedSwiz x r symm reach w hvalid hswizRank hposL hdvd
    hpow2 hHist hScatter hSwiz hsorted_mem htiled_mem hexperts_mem hntp_mem host bufs hgrid hgather
    gsrc

/-- **Whole-launch composition from `int32` routing + swizzle models into post-#1432
`Consumer.consumer_barrier_launch`**: sits **beside** `Consumer.consumer_barrier_launch`,
carrying `Int32NoOverflow` and ONLY A20 `d6_fixed_allgather_gathered`. -/
theorem routing_swizzle_i32_to_consumer_barrier_launch (σ₀ : DistState) (rank : Rank)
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
    (hno : Int32NoOverflow cfg localTpSize ntilesNextPow2)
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
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).1)
    (htiled_mem : tbl (σ₀.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.tiledM)
    (hexperts_mem : tbl (σ₀.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.expertIds)
    (hntp_mem : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 =
      (runRoutingAndSwizzleI32 cfg topkIds staleSorted staleSwiz swizRank localTpSize
        ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)).2.ntiles)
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
  obtain ⟨hsorted, hexp, htiled, -, -, hntI⟩ :=
    runRoutingAndSwizzleI32_eq cfg topkIds staleSorted staleSwiz swizRank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwiz hno hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
  rw [hsorted] at hsorted_mem
  rw [htiled] at htiled_mem
  rw [hexp] at hexperts_mem
  rw [hntI] at hntp_mem
  exact routing_swizzle_to_consumer_barrier_launch σ₀ rank cfg K bk posBk a b c bar sorted experts
    tiled segS segE ntiles BN G N sam sak sbe sbk sbn scm scn topkIds staleSorted staleSwiz
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz x r symm reach w hvalid
    hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hsorted_mem htiled_mem hexperts_mem hntp_mem
    host bufs hgrid hgather gsrc

#axiomsClean runRoutingAndSwizzleI32_eq
#axiomsClean routing_swizzle_i32_discharges_routingTables
#axiomsClean routing_swizzle_i32_to_consumer_launch
#axiomsClean routing_swizzle_i32_to_consumer_barrier_launch

/--
info: Trust assumptions used by runRoutingAndSwizzleI32_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions runRoutingAndSwizzleI32_eq

/--
info: Trust assumptions used by routing_swizzle_i32_discharges_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_i32_discharges_routingTables

/--
info: Trust assumptions used by routing_swizzle_i32_to_consumer_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_i32_to_consumer_launch

/--
info: Trust assumptions used by routing_swizzle_i32_to_consumer_barrier_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_i32_to_consumer_barrier_launch

/-! ## Section 6: Non-vacuous concrete instances & sharp overflow negatives -/

/-- `demoCfg` (`M = 4`, 2 ranks, 2 experts, `BM = 2`, `ntilesNextPow2 = 4`) satisfies
`Int32NoOverflow`. -/
theorem demo_int32NoOverflow : Int32NoOverflow demoCfg 2 4 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> decide

/-- Concrete `int32` routing + swizzle output on `demoCfg` (`rank = 1`, `ntilesNextPow2 = 4`). -/
def demoI32Res : (Nat → Int) × SwizzleOutputsI32 :=
  runRoutingAndSwizzleI32 demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
    demoSchedA demoSchedA (demoSwizSched.map Fin.val)

/-- Non-vacuous concrete `int32` instance on `demoCfg`: satisfies `Int32NoOverflow`, agrees
identically with `demoSwizRes` (`tiled_m = [1, 0, 2]`, `ntiles = 3`), and discharges
`RoutingTables` through the `int32` models with zero trust assumptions. -/
theorem demo_int32_routing_discharge :
    Int32NoOverflow demoCfg 2 4 ∧
    demoI32Res.2.ntiles = 3 ∧
    demoI32Res.2.tiledM 0 = 1 ∧ demoI32Res.2.tiledM 1 = 0 ∧ demoI32Res.2.tiledM 2 = 2 ∧
    RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoI32Res.2.tiledM demoI32Res.1 demoI32Res.2.expertIds demoTopkIds := by
  obtain ⟨hnt, -, hrt⟩ :=
    routing_swizzle_i32_discharges_routingTables demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
      demoSchedA demoSchedA demoSwizSched demo_int32NoOverflow demoTopkIds_valid (by decide)
      (by decide) (by decide) (by rw [demo_ntilesPad_eq]; decide)
      demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
  obtain ⟨-, -, htiled, -, -, -⟩ :=
    runRoutingAndSwizzleI32_eq demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
      demoSchedA demoSchedA demoSwizSched demo_int32NoOverflow demoTopkIds_valid (by decide)
      (by decide) (by decide) (by rw [demo_ntilesPad_eq]; decide)
      demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
  have hnt3 : demoI32Res.2.ntiles = 3 := by
    change (runRoutingAndSwizzleI32 demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
      demoSchedA demoSchedA (demoSwizSched.map Fin.val)).2.ntiles = 3
    rw [hnt, demo_ntilesPad_eq]; rfl
  have hrt3 : RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoI32Res.2.tiledM demoI32Res.1 demoI32Res.2.expertIds demoTopkIds := by
    change RoutingTables _ _ (3 : Int).toNat _ _ _ _ _
    rw [← hnt3]
    exact hrt
  have ht0 : demoI32Res.2.tiledM 0 = 1 := by
    change (runRoutingAndSwizzleI32 demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
      demoSchedA demoSchedA (demoSwizSched.map Fin.val)).2.tiledM 0 = 1
    rw [htiled]; exact demoSwizRes_vals.2.1
  have ht1 : demoI32Res.2.tiledM 1 = 0 := by
    change (runRoutingAndSwizzleI32 demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
      demoSchedA demoSchedA (demoSwizSched.map Fin.val)).2.tiledM 1 = 0
    rw [htiled]; exact demoSwizRes_vals.2.2.1
  have ht2 : demoI32Res.2.tiledM 2 = 2 := by
    change (runRoutingAndSwizzleI32 demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
      demoSchedA demoSchedA (demoSwizSched.map Fin.val)).2.tiledM 2 = 2
    rw [htiled]; exact demoSwizRes_vals.2.2.2.1
  exact ⟨demo_int32NoOverflow, hnt3, ht0, ht1, ht2, hrt3⟩

/-- Concrete `int32` witness through signed `consumerLaunch` with exact FP16 output
`[2, 3, 4, 10]`, carrying ONLY A20 `d6_fixed_allgather_gathered`. -/
theorem demo_int32_consumer_launch_values
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let swizOut : SwizzleOutputs := {
      expertIds := demoI32Res.2.expertIds
      tiledM := demoI32Res.2.tiledM
      segmentStart := demoI32Res.2.segmentStart
      segmentEnd := demoI32Res.2.segmentEnd
      ntiles := demoI32Res.2.ntiles.toNat }
    let st := swizBlockState 3 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      demoI32Res.1 swizOut
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 demoShape.bk 1
      demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0 (3 * ((1 + 1 - 1) / 1)) symm reach w
    SoundLaunch l ∧ DRF l (DistState.single st) ∧ Completes l (DistState.single st) ∧
    (∀ s f, Run l (l.initial (DistState.single st)) s f → Complete f →
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = MemCell.of .fp16 (some 4) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = MemCell.of .fp16 (some 10)) := by
  obtain ⟨hsorted, hexp, htiled, hss, hse, hntI⟩ :=
    runRoutingAndSwizzleI32_eq demoCfg demoTopkIds demoStale demoSwizStale 1 2 4
      demoSchedA demoSchedA demoSwizSched demo_int32NoOverflow demoTopkIds_valid (by decide)
      (by decide) (by decide) (by rw [demo_ntilesPad_eq]; decide)
      demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
  have hst_eq : ({
      expertIds := demoI32Res.2.expertIds
      tiledM := demoI32Res.2.tiledM
      segmentStart := demoI32Res.2.segmentStart
      segmentEnd := demoI32Res.2.segmentEnd
      ntiles := demoI32Res.2.ntiles.toNat } : SwizzleOutputs) = demoSwizRes.2 := by
    have hexp' : demoI32Res.2.expertIds = demoSwizRes.2.expertIds := hexp
    have htiled' : demoI32Res.2.tiledM = demoSwizRes.2.tiledM := htiled
    have hss' : demoI32Res.2.segmentStart = demoSwizRes.2.segmentStart := hss
    have hse' : demoI32Res.2.segmentEnd = demoSwizRes.2.segmentEnd := hse
    have hnt' : demoI32Res.2.ntiles.toNat = demoSwizRes.2.ntiles := by
      have h1 : demoI32Res.2.ntiles = (demoSwizRes.2.ntiles : Int) := hntI
      rw [h1, Int.toNat_natCast]
    cases h2 : demoSwizRes.2
    simp only [SwizzleOutputs.mk.injEq]
    exact ⟨hexp'.trans (by rw [h2]), htiled'.trans (by rw [h2]), hss'.trans (by rw [h2]),
      hse'.trans (by rw [h2]), hnt'.trans (by rw [h2])⟩
  have hs1_eq : demoI32Res.1 = demoSwizRes.1 := hsorted
  dsimp only
  rw [hst_eq, hs1_eq]
  obtain ⟨-, -, -, hS, hD, hC, hOut⟩ := demo_swizzle_consumer_launch_values symm reach w gsrc
  exact ⟨hS, hD, hC, hOut⟩

/-! ### Sharp boundary pair: `tileSizeM = 2^30 - 1` (passes) vs `tileSizeM = 2^30` (wraps & fails) -/

/-- Boundary-below configuration: `tpSize = 2, rows = 1, topk = 1, numExperts = 2,
tileSizeM = 2^30 - 1` (`numBlockM * tileSizeM = 2^31 - 2 < 2^31`). -/
def cfgBoundaryBelow : RoutingConfig where
  tpSize := 2
  rows := 1
  topk := 1
  numExperts := 2
  tileSizeM := 2 ^ 30 - 1
  posTp := by decide
  posRows := by decide
  posTopk := by decide
  posExperts := by decide
  posTile := by decide

theorem boundary_below_int32NoOverflow : Int32NoOverflow cfgBoundaryBelow 2 2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> decide

/-- Literally one unit below `tileSizeM = 2^30`: `cfgBoundaryBelow` (`numBlockM * tileSizeM = 2^31 - 2`)
satisfies `Int32NoOverflow` and discharges `RoutingTables` via `runRoutingAndSwizzleI32`. -/
theorem boundary_below_int32_discharge :
    let topk : Nat → Nat := fun t => t
    let schedP1 : List (Fin cfgBoundaryBelow.M) := List.finRange cfgBoundaryBelow.M
    let schedP2 : List (Fin (ntilesFrom cfgBoundaryBelow
      (runCalcSortedGatherIndex cfgBoundaryBelow topk (fun _ => 0) schedP1 schedP1).1)) :=
      List.finRange _
    let resI := runRoutingAndSwizzleI32 cfgBoundaryBelow topk (fun _ => 0) demoSwizStale 0 2 2
      schedP1 schedP1 (schedP2.map Fin.val)
    Int32NoOverflow cfgBoundaryBelow 2 2 ∧
    resI.2.ntiles = 2 ∧
    RoutingTables cfgBoundaryBelow.M cfgBoundaryBelow.tileSizeM 2 cfgBoundaryBelow.numBlockM
      resI.2.tiledM resI.1 resI.2.expertIds topk := by
  dsimp only
  have hvalid : ValidTopkIds cfgBoundaryBelow (fun t => t) := by
    intro t ht; change t < 2 at ht; exact ht
  have hnt2 : ntilesPad cfgBoundaryBelow (fun t => t) = 2 := by decide
  have hHist : IsAtomicSchedule cfgBoundaryBelow.M (List.finRange cfgBoundaryBelow.M) :=
    ⟨List.nodup_finRange _, fun t => List.mem_finRange t⟩
  have hSwiz : IsAtomicSchedule _ (List.finRange (ntilesFrom cfgBoundaryBelow
      (runCalcSortedGatherIndex cfgBoundaryBelow (fun t => t) (fun _ => 0)
        (List.finRange cfgBoundaryBelow.M) (List.finRange cfgBoundaryBelow.M)).1)) :=
    ⟨List.nodup_finRange _, fun u => List.mem_finRange u⟩
  have hpow2 : ntilesPad cfgBoundaryBelow (fun t => t) ≤ 2 := by rw [hnt2]
  set schedP2 := List.finRange (ntilesFrom cfgBoundaryBelow
      (runCalcSortedGatherIndex cfgBoundaryBelow (fun t => t) (fun _ => 0)
        (List.finRange cfgBoundaryBelow.M) (List.finRange cfgBoundaryBelow.M)).1)
  obtain ⟨hnt, -, hrt⟩ :=
    routing_swizzle_i32_discharges_routingTables cfgBoundaryBelow (fun t => t) (fun _ => 0)
      demoSwizStale 0 2 2 (List.finRange cfgBoundaryBelow.M) (List.finRange cfgBoundaryBelow.M)
      schedP2 boundary_below_int32NoOverflow hvalid (by decide) (by decide)
      (by decide) hpow2 hHist hHist hSwiz
  rw [hnt2] at hnt
  have htoNat : (runRoutingAndSwizzleI32 cfgBoundaryBelow (fun t => t) (fun _ => 0) demoSwizStale
      0 2 2 (List.finRange cfgBoundaryBelow.M) (List.finRange cfgBoundaryBelow.M)
      (schedP2.map Fin.val)).2.ntiles.toNat = 2 := by
    rw [hnt]; rfl
  rw [htoNat] at hrt
  exact ⟨boundary_below_int32NoOverflow, hnt, hrt⟩

/-- **Overflow Negative 1 (`M_pad = ntiles * BLOCK_SIZE_M` crosses `2^31`)**:
`tpSize = 2, rows = 1, topk = 1, numExperts = 2, tileSizeM = 2^30` (`numBlockM * tileSizeM = 2^31`,
just past the bound `< 2^31`). -/
def cfgOverflowMPad : RoutingConfig where
  tpSize := 2
  rows := 1
  topk := 1
  numExperts := 2
  tileSizeM := 2 ^ 30
  posTp := by decide
  posRows := by decide
  posTopk := by decide
  posExperts := by decide
  posTile := by decide

/-- On `cfgOverflowMPad` (`numBlockM * tileSizeM = 2^31`), `Int32NoOverflow` fails, `M_pad` wraps
in `int32` to `-2^31` (disagreeing with `Nat` `M_pad = 2^31`), Phase 4 skips `0xffffffff` padding,
and the wrapped `int32` output refutes `RoutingTables` (both `cover` uniqueness with `stale = 0`
and `expert` consistency with `stale = 1`). -/
theorem overflow_mpad_wraps_and_fails_routingTables :
    let topk : Nat → Nat := fun t => t
    let schedP1 : List (Fin cfgOverflowMPad.M) := List.finRange cfgOverflowMPad.M
    let out1I := runCalcSortedGatherIndexI32 cfgOverflowMPad topk (fun _ => 0) schedP1 schedP1
    let out1N := runCalcSortedGatherIndex cfgOverflowMPad topk (fun _ => 0) schedP1 schedP1
    let resI0 := runRoutingAndSwizzleI32 cfgOverflowMPad topk (fun _ => 0) demoSwizStale 0 2 2
      schedP1 schedP1 [0, 1]
    let resI1 := runRoutingAndSwizzleI32 cfgOverflowMPad topk (fun _ => 1) demoSwizStale 0 2 2
      schedP1 schedP1 [0, 1]
    ¬ Int32NoOverflow cfgOverflowMPad 2 2 ∧
    out1I.2.1 = -(2 ^ 31 : Int) ∧
    out1N.2.1 = 2 ^ 31 ∧
    out1I.2.2 ≠ out1N.2.2 ∧
    ¬ RoutingTables cfgOverflowMPad.M cfgOverflowMPad.tileSizeM 2 cfgOverflowMPad.numBlockM
      resI0.2.tiledM resI0.1 resI0.2.expertIds topk ∧
    ¬ RoutingTables cfgOverflowMPad.M cfgOverflowMPad.tileSizeM 2 cfgOverflowMPad.numBlockM
      resI1.2.tiledM resI1.1 resI1.2.expertIds topk := by
  dsimp only
  have hnotno : ¬ Int32NoOverflow cfgOverflowMPad 2 2 := by
    intro h
    have hlt := h.padded_slots_lt
    revert hlt
    decide
  have hmpI : (runCalcSortedGatherIndexI32 cfgOverflowMPad (fun t => t) (fun _ => 0)
      (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M)).2.1 = -(2 ^ 31 : Int) := by
    decide
  have hmpN : (runCalcSortedGatherIndex cfgOverflowMPad (fun t => t) (fun _ => 0)
      (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M)).2.1 = 2 ^ 31 := by
    decide
  have hne : (runCalcSortedGatherIndexI32 cfgOverflowMPad (fun t => t) (fun _ => 0)
      (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M)).2.2 ≠
      (runCalcSortedGatherIndex cfgOverflowMPad (fun t => t) (fun _ => 0)
      (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M)).2.2 := by
    intro heq
    have h1 := congrFun heq 1
    revert h1
    decide
  have hfail0 : ¬ RoutingTables cfgOverflowMPad.M cfgOverflowMPad.tileSizeM 2
      cfgOverflowMPad.numBlockM
      (runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 0) demoSwizStale 0 2 2
        (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).2.tiledM
      (runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 0) demoSwizStale 0 2 2
        (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).1
      (runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 0) demoSwizStale 0 2 2
        (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).2.expertIds
      (fun t => t) := by
    intro hrt
    -- Both `(0, 0)` and `(0, 1)` hold slot `0`, violating `RoutingTables.cover` uniqueness!
    have h00 : (runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 0) demoSwizStale
        0 2 2 (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).1
        (((runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 0) demoSwizStale
          0 2 2 (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).2.tiledM 0).toNat
          * cfgOverflowMPad.tileSizeM + 0) = (0 : Int) := by decide
    have h01 : (runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 0) demoSwizStale
        0 2 2 (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).1
        (((runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 0) demoSwizStale
          0 2 2 (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).2.tiledM 0).toNat
          * cfgOverflowMPad.tileSizeM + 1) = (0 : Int) := by decide
    have hbm_pos0 : 0 < cfgOverflowMPad.tileSizeM := by change 0 < 2 ^ 30; omega
    have hbm_pos1 : 1 < cfgOverflowMPad.tileSizeM := by change 1 < 2 ^ 30; omega
    obtain ⟨p, -, huniq⟩ := hrt.cover 0 (by decide)
    have hp0 := huniq (0, 0) ⟨by decide, hbm_pos0, h00⟩
    have hp1 := huniq (0, 1) ⟨by decide, hbm_pos1, h01⟩
    have h0eq1 : (0, 0) = (0, 1) := hp0.trans hp1.symm
    cases h0eq1
  have hfail1 : ¬ RoutingTables cfgOverflowMPad.M cfgOverflowMPad.tileSizeM 2
      cfgOverflowMPad.numBlockM
      (runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 1) demoSwizStale 0 2 2
        (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).2.tiledM
      (runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 1) demoSwizStale 0 2 2
        (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).1
      (runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 1) demoSwizStale 0 2 2
        (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).2.expertIds
      (fun t => t) := by
    intro hrt
    -- Lane `(0, 1)` of tile 0 (expert 0) holds stale slot `1` (expert 1), violating `RoutingTables.expert`!
    have h01 : (runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 1) demoSwizStale
        0 2 2 (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).1
        (((runRoutingAndSwizzleI32 cfgOverflowMPad (fun t => t) (fun _ => 1) demoSwizStale
          0 2 2 (List.finRange cfgOverflowMPad.M) (List.finRange cfgOverflowMPad.M) [0, 1]).2.tiledM 0).toNat
          * cfgOverflowMPad.tileSizeM + 1) = (1 : Int) := by decide
    have hbm_pos1 : 1 < cfgOverflowMPad.tileSizeM := by change 1 < 2 ^ 30; omega
    have hexp := hrt.expert 0 (by decide) 1 hbm_pos1 1 (by decide) h01
    revert hexp
    decide
  exact ⟨hnotno, hmpI, hmpN, hne, hfail0, hfail1⟩

/-- **Overflow Negative 2 (scatter offset `ntokens_pad_by_expert_acc` wraps negative)**:
`tpSize = 1, rows = 3, topk = 1, numExperts = 3, tileSizeM = 2^30`.
Even when stale memory is pre-initialized to `-1`, `padAcc_i32 1` wraps to `-2^31`, so token `2`
is scattered to `-2^31` (lost!) and EVERY nonnegative lane holds `0`, `1`, or `-1`, refuting
`RoutingTables.cover` at `t = 2`! -/
def cfgOverflowScatter : RoutingConfig where
  tpSize := 1
  rows := 3
  topk := 1
  numExperts := 3
  tileSizeM := 2 ^ 30
  posTp := by decide
  posRows := by decide
  posTopk := by decide
  posExperts := by decide
  posTile := by decide

theorem overflow_scatter_offset_wraps_and_fails_routingTables :
    let topk : Nat → Nat := fun t => t
    let schedP1 : List (Fin cfgOverflowScatter.M) := List.finRange cfgOverflowScatter.M
    let resI := runRoutingAndSwizzleI32 cfgOverflowScatter topk (fun _ => -1) demoSwizStale 0 1 4
      schedP1 schedP1 [0, 1, 2]
    ¬ Int32NoOverflow cfgOverflowScatter 1 4 ∧
    (∀ o : Nat, resI.1 o ≠ (2 : Int)) ∧
    ¬ RoutingTables cfgOverflowScatter.M cfgOverflowScatter.tileSizeM 3 cfgOverflowScatter.numBlockM
      resI.2.tiledM resI.1 resI.2.expertIds topk := by
  dsimp only
  have hnotno : ¬ Int32NoOverflow cfgOverflowScatter 1 4 := by
    intro h
    have hlt := h.padded_slots_lt
    revert hlt
    decide
  have hmiss : ∀ o : Nat,
      (runRoutingAndSwizzleI32 cfgOverflowScatter (fun t => t) (fun _ => -1) demoSwizStale 0 1 4
        (List.finRange cfgOverflowScatter.M) (List.finRange cfgOverflowScatter.M) [0, 1, 2]).1 o ≠ (2 : Int) := by
    intro o
    unfold runRoutingAndSwizzleI32 runCalcSortedGatherIndexI32
    dsimp only
    set hist := runHistPhaseI32 cfgOverflowScatter (fun t => t) (List.finRange cfgOverflowScatter.M)
    set padAcc := ntokensPadByExpertAccFromI32 cfgOverflowScatter hist
    set rankAcc := ntokensByExpertByRankAccFromI32 hist
    have hpad0 : padAcc 0 = 1073741824 := by decide
    have hpad1 : padAcc 1 = -2147483648 := by decide
    have hmp : mPadFromI32 cfgOverflowScatter hist = -1073741824 := by decide
    have hinit : padInitBufferI32 (-1073741824) (fun _ => -1) = fun _ => -1 := by
      funext x
      unfold padInitBufferI32
      rw [if_neg (by omega)]
    rw [hmp, hinit]
    unfold runScatterPhaseI32
    have hntS : i32Mul (wrapI32 (cfgOverflowScatter.tpSize : Int)) (wrapI32 (cfgOverflowScatter.rows : Int)) = 3 := by decide
    have hnrS : i32Div 3 (wrapI32 (cfgOverflowScatter.tpSize : Int)) = 3 := by decide
    have hmprS : i32Mul 3 (wrapI32 (cfgOverflowScatter.topk : Int)) = 3 := by decide
    dsimp only
    rw [hntS, hnrS, hmprS]
    have hfr : List.finRange cfgOverflowScatter.M = [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩] := rfl
    rw [hfr, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_nil]
    have hstep0 : scatterStepI32 cfgOverflowScatter (fun t => t) 3 3 padAcc rankAcc
        (fun _ _ => 0, fun _ => -1) ⟨0, by decide⟩ =
        (histStepI32 cfgOverflowScatter (fun t => t) 3 3 (fun _ _ => 0) ⟨0, by decide⟩,
         fun (x : Nat) => if (x : Int) = 0 then 0 else -1) := by
      unfold scatterStepI32; rfl
    rw [hstep0]
    set h1 := histStepI32 cfgOverflowScatter (fun t => t) 3 3 (fun _ _ => 0) ⟨0, by decide⟩
    have hh1 : h1 0 1 = 0 := by decide
    have hstep1 : scatterStepI32 cfgOverflowScatter (fun t => t) 3 3 padAcc rankAcc
        (h1, fun (x : Nat) => if (x : Int) = 0 then 0 else -1) ⟨1, by decide⟩ =
        (histStepI32 cfgOverflowScatter (fun t => t) 3 3 h1 ⟨1, by decide⟩,
         fun (x : Nat) => if (x : Int) = 1073741824 then 1 else if (x : Int) = 0 then 0 else -1) := by
      unfold scatterStepI32
      dsimp only
      rw [show wrapI32 ((1 : Nat) : Int) = 1 from rfl, if_pos (by decide : (1 : Int) < 3),
        show i32Div 1 3 = 0 from rfl, show i32Sub 1 1 = 0 from rfl,
        if_neg (by decide : ¬ (1 : Int) = 0),
        if_pos rfl, Int.toNat_zero, hpad0, show Int.toNat 1 = 1 from rfl, hh1,
        show i32Add (i32Add 1073741824 0) 0 = 1073741824 from rfl]
    rw [hstep1]
    set h2 := histStepI32 cfgOverflowScatter (fun t => t) 3 3 h1 ⟨1, by decide⟩
    have hh2 : h2 0 2 = 0 := by decide
    have hstep2 : scatterStepI32 cfgOverflowScatter (fun t => t) 3 3 padAcc rankAcc
        (h2, fun (x : Nat) => if (x : Int) = 1073741824 then 1 else if (x : Int) = 0 then 0 else -1) ⟨2, by decide⟩ =
        (histStepI32 cfgOverflowScatter (fun t => t) 3 3 h2 ⟨2, by decide⟩,
         fun (x : Nat) => if (x : Int) = -2147483648 then 2
           else if (x : Int) = 1073741824 then 1 else if (x : Int) = 0 then 0 else -1) := by
      unfold scatterStepI32
      dsimp only
      rw [show wrapI32 ((2 : Nat) : Int) = 2 from rfl, if_pos (by decide : (2 : Int) < 3),
        show i32Div 2 3 = 0 from rfl, show i32Sub 2 1 = 1 from rfl,
        if_neg (by decide : ¬ (2 : Int) = 0), if_pos rfl,
        show Int.toNat 1 = 1 from rfl, hpad1, show Int.toNat 0 = 0 from rfl,
        show Int.toNat 2 = 2 from rfl, hh2,
        show i32Add (i32Add (-2147483648) 0) 0 = -2147483648 from rfl]
    rw [hstep2]
    dsimp only
    rw [if_neg (by omega : ¬ (o : Int) = -2147483648)]
    split_ifs <;> omega
  refine ⟨hnotno, hmiss, ?_⟩
  intro hrt
  obtain ⟨⟨pm, i⟩, ⟨_, _, hval⟩, -⟩ := hrt.cover 2 (by decide)
  exact hmiss _ hval

/-- **Overflow Negative 3 (`M = ntokens * topk = 2^31` crosses `2^31`)**:
`tpSize = 1, rows = 2^30, topk = 2, numExperts = 1, tileSizeM = 1`.
`ntokens = 2^30` and `topk = 2` both fit in `int32`, but `M = ntokens * topk` wraps to `-2^31`,
masking off EVERY lane in `calc_sorted_gather_index_kernel` for ANY schedule `(schedHist, schedScatter)`
and producing `ntiles = 0`, refuting `RoutingTables`! -/
def cfgOverflowM : RoutingConfig where
  tpSize := 1
  rows := 2 ^ 30
  topk := 2
  numExperts := 1
  tileSizeM := 1
  posTp := by decide
  posRows := by decide
  posTopk := by decide
  posExperts := by decide
  posTile := by decide

private theorem histStepI32_of_not_lt (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (mI32 mPerRankI32 : Int) (counter : HistI32) (t : Fin cfg.M)
    (hge : ¬ wrapI32 (t.val : Int) < mI32) :
    histStepI32 cfg topkIds mI32 mPerRankI32 counter t = counter := by
  unfold histStepI32
  rw [if_neg hge]

private theorem scatterStepI32_of_not_lt (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (mI32 mPerRankI32 : Int) (padAcc : Nat → Int) (rankAcc : Nat → Nat → Int)
    (st : HistI32 × (Nat → Int)) (t : Fin cfg.M)
    (hge : ¬ wrapI32 (t.val : Int) < mI32) :
    scatterStepI32 cfg topkIds mI32 mPerRankI32 padAcc rankAcc st t = st := by
  unfold scatterStepI32
  rw [if_neg hge]

theorem overflow_M_wraps_and_fails_routingTables
    (topkIds : Nat → Nat) (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (schedHist schedScatter : List (Fin cfgOverflowM.M)) (schedSwiz : List Nat) :
    let out1 := runCalcSortedGatherIndexI32 cfgOverflowM topkIds staleSorted schedHist schedScatter
    let resI := runRoutingAndSwizzleI32 cfgOverflowM topkIds staleSorted staleSwiz 0 1 1
      schedHist schedScatter schedSwiz
    ¬ Int32NoOverflow cfgOverflowM 1 1 ∧
    (∀ r e, out1.1 r e = 0) ∧
    out1.2.1 = 0 ∧
    resI.2.ntiles = 0 ∧
    ¬ RoutingTables cfgOverflowM.M cfgOverflowM.tileSizeM resI.2.ntiles.toNat
      cfgOverflowM.numBlockM resI.2.tiledM resI.1 resI.2.expertIds topkIds := by
  have hnotno : ¬ Int32NoOverflow cfgOverflowM 1 1 := by
    intro h
    have hlt : cfgOverflowM.M + cfgOverflowM.tileSizeM < 2 ^ 31 := h.cdiv_arg_lt
    have heq1 : cfgOverflowM.M + cfgOverflowM.tileSizeM = 2147483649 := rfl
    have heq2 : 2 ^ 31 = 2147483648 := rfl
    rw [heq1, heq2] at hlt
    exact absurd hlt (by decide)
  have hge_wrap : ∀ n : Nat, ¬ wrapI32 (n : Int) < -2147483648 := by
    intro n
    exact not_lt_of_ge (wrapI32_inInt32 (n : Int)).1
  have hhist_zero : ∀ (l : List (Fin cfgOverflowM.M)),
      l.foldl (histStepI32 cfgOverflowM topkIds (-2147483648) (-2147483648)) (fun _ _ => 0) =
        fun _ _ => 0 := by
    intro l
    induction l using List.reverseRecOn with
    | nil => rfl
    | append_singleton l t ih =>
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil,
        histStepI32_of_not_lt cfgOverflowM topkIds (-2147483648) (-2147483648) _ t (hge_wrap t.val)]
      exact ih
  have h1 : i32Mul (wrapI32 (cfgOverflowM.tpSize : Int)) (wrapI32 (cfgOverflowM.rows : Int)) = 1073741824 := by decide
  have h2 : i32Div 1073741824 (wrapI32 (cfgOverflowM.tpSize : Int)) = 1073741824 := by decide
  have h3 : i32Mul 1073741824 (wrapI32 (cfgOverflowM.topk : Int)) = -2147483648 := by decide
  have hrunH : runHistPhaseI32 cfgOverflowM topkIds schedHist = fun _ _ => 0 := by
    unfold runHistPhaseI32
    dsimp only
    rw [h1, h2, h3]
    exact hhist_zero schedHist
  have hsc_zero : ∀ (padAcc : Nat → Int) (rankAcc : Nat → Nat → Int) (init : Nat → Int)
      (l : List (Fin cfgOverflowM.M)),
      (runScatterPhaseI32 cfgOverflowM topkIds padAcc rankAcc init l).1 = fun _ _ => 0 := by
    intro padAcc rankAcc init l
    unfold runScatterPhaseI32
    dsimp only
    rw [h1, h2, h3]
    induction l using List.reverseRecOn with
    | nil => rfl
    | append_singleton l t ih =>
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil,
        scatterStepI32_of_not_lt cfgOverflowM topkIds (-2147483648) (-2147483648) padAcc rankAcc _ t (hge_wrap t.val)]
      exact ih
  have hmp0 : mPadFromI32 cfgOverflowM (fun _ _ => 0) = 0 := by decide
  have hnt0 : ntilesFromI32 cfgOverflowM (fun _ _ => 0) = 0 := by decide
  have hnt_scatter : ∀ (f1 f2 f3 f4 : Nat → Int) (l : List Nat),
      (scatterSwizzleOutputsI32 f1 f2 f3 f4 staleSwiz 0 l).ntiles = 0 := by
    intro f1 f2 f3 f4 l
    induction l using List.reverseRecOn with
    | nil => rfl
    | append_singleton l u ih =>
      unfold scatterSwizzleOutputsI32 at ih ⊢
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      exact ih
  have hout1_cnt : ∀ r e,
      (runCalcSortedGatherIndexI32 cfgOverflowM topkIds staleSorted schedHist schedScatter).1 r e = 0 := by
    intro r e
    unfold runCalcSortedGatherIndexI32; dsimp only
    rw [hsc_zero]
  have hout1_mp :
      (runCalcSortedGatherIndexI32 cfgOverflowM topkIds staleSorted schedHist schedScatter).2.1 = 0 := by
    unfold runCalcSortedGatherIndexI32; dsimp only
    rw [hrunH, hmp0]
  have hres_nt : (runRoutingAndSwizzleI32 cfgOverflowM topkIds staleSorted staleSwiz 0 1 1
      schedHist schedScatter schedSwiz).2.ntiles = 0 := by
    unfold runRoutingAndSwizzleI32 runThreadblockSwizzleI32; dsimp only
    have hcnt_fn : (runCalcSortedGatherIndexI32 cfgOverflowM topkIds staleSorted schedHist schedScatter).1 =
        fun _ _ => 0 := funext fun r => funext fun e => hout1_cnt r e
    rw [hcnt_fn, hnt0]
    exact hnt_scatter _ _ _ _ _
  refine ⟨hnotno, hout1_cnt, hout1_mp, hres_nt, ?_⟩
  intro hrt
  rw [hres_nt] at hrt
  have hMpos : 0 < cfgOverflowM.M := by
    have heq : cfgOverflowM.M = 2147483648 := rfl
    rw [heq]; decide
  obtain ⟨p, ⟨hlt, _, _⟩, -⟩ := hrt.cover 0 hMpos
  exact Nat.not_lt_zero _ hlt

/-- **Overflow Negative 4 (`2 * TP_SIZE > 2^31` wraps `segment_to_stage` negative)**:
at `tpSize = localTpSize = 2^30 + 1` (literally 1 past `2 * tpSize ≤ 2^31`),
`segmentToStageI32 (2^30) 0 (2^30 + 1) (2^30 + 1)` wraps to `-(2^30 - 2) < 0` (out of `[0, tpSize)`),
disagreeing with `segmentToStageInt` (`2^30`). -/
theorem overflow_stage_span_wraps_negative :
    segmentToStageI32 (2 ^ 30 : Int) 0 (2 ^ 30 + 1 : Int) (2 ^ 30 + 1 : Int) = -1073741822 ∧
    segmentToStageInt (2 ^ 30) 0 (2 ^ 30 + 1) (2 ^ 30 + 1) = (2 ^ 30 : Int) ∧
    segmentToStageI32 (2 ^ 30 : Int) 0 (2 ^ 30 + 1 : Int) (2 ^ 30 + 1 : Int) < 0 := by
  decide

/-- **Overflow Negative 5 (stage prefix sum wraps negative when summing to `2^31`)**:
two stages each with `2^30` tiles wrap `ntilesByExpertByStageAccFromI32` to `-2^31 < 0`,
disagreeing with `ntilesByExpertByStageAccFrom` (`2^31`). -/
theorem overflow_stage_prefix_sum_wraps :
    let cntI : StageHistI32 := fun _ s => if s < 2 then (2 ^ 30 : Int) else 0
    let cntN : StageHist := fun _ s => if s < 2 then 2 ^ 30 else 0
    ntilesByExpertByStageAccFromI32 cntI 0 1 = -(2 ^ 31 : Int) ∧
    ntilesByExpertByStageAccFrom cntN 0 1 = 2 ^ 31 ∧
    ntilesByExpertByStageAccFromI32 cntI 0 1 < 0 := by
  decide

#axiomsClean demo_int32_routing_discharge
#axiomsClean demo_int32_consumer_launch_values
#axiomsClean boundary_below_int32_discharge
#axiomsClean overflow_mpad_wraps_and_fails_routingTables
#axiomsClean overflow_scatter_offset_wraps_and_fails_routingTables
#axiomsClean overflow_M_wraps_and_fails_routingTables
#axiomsClean overflow_stage_span_wraps_negative
#axiomsClean overflow_stage_prefix_sum_wraps

/--
info: Trust assumptions used by demo_int32_routing_discharge:
  none
-/
#guard_msgs in
#print_trust_assumptions demo_int32_routing_discharge

/--
info: Trust assumptions used by demo_int32_consumer_launch_values:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_int32_consumer_launch_values

/--
info: Trust assumptions used by boundary_below_int32_discharge:
  none
-/
#guard_msgs in
#print_trust_assumptions boundary_below_int32_discharge

/--
info: Trust assumptions used by overflow_mpad_wraps_and_fails_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_mpad_wraps_and_fails_routingTables

/--
info: Trust assumptions used by overflow_scatter_offset_wraps_and_fails_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_scatter_offset_wraps_and_fails_routingTables

/--
info: Trust assumptions used by overflow_M_wraps_and_fails_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_M_wraps_and_fails_routingTables

/--
info: Trust assumptions used by overflow_stage_span_wraps_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_stage_span_wraps_negative

/--
info: Trust assumptions used by overflow_stage_prefix_sum_wraps:
  none
-/
#guard_msgs in
#print_trust_assumptions overflow_stage_prefix_sum_wraps

end VeriTile.Bench.MoeAGGroupGemm.Int32Bridge
