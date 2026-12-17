import bench.dist.moe.allgather_group_gemm.Proofs.SwizzleKernel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D6 Host Launch Bound Discharging `hpow2` (#1969, #1446 follow-up)

Discharges the `hpow2 : ntilesPad cfg topkIds ≤ ntilesNextPow2` premise of
`threadblockSwizzle_discharges_swizzlePerm`, `routing_swizzle_discharges_routingTables`,
`routing_swizzle_to_consumer_launch`, `routing_swizzle_to_consumer_barrier_launch`, and
`swizzle_atomic_order_independent_consumer_output` directly from the host launch formula in
`sort_topk_ids_align_block_size` (`allgather_group_gemm_fixed.py:216, 230, 255`):

```python
ntiles_pad_approx = triton.cdiv(ntokens * topk, block_size) + num_experts
ntiles_next_pow_of_2 = triton.next_power_of_2(ntiles_pad_approx)
```

1. **Host formula and arithmetic discharge (`#print_trust_assumptions`: `none`)**:
   - `tritonNextPowerOf2`, `hostNtilesPadApprox`, `hostNtilesNextPow2`: Lean definitions matching
     `sort_topk_ids_align_block_size` (and `VeriTile.Dist.Frontend.TritonExt.Constexpr` for
     `next_power_of_2`, linked by `tritonNextPowerOf2_eq_nextPowerOfTwo`).
   - `hostNtilesPadApprox_eq_numBlockM_add_one`: proves
     `hostNtilesPadApprox cfg = cdiv M BM + E = cfg.numBlockM + 1`.
   - `numBlockM_add_one_le_hostNtilesNextPow2` and `ntilesPad_le_hostNtilesNextPow2`: combine
     `le_tritonNextPowerOf2` with `ntilesPad_le_numBlockM` to prove
     `ntilesPad cfg topkIds ≤ cfg.numBlockM < cfg.numBlockM + 1 = hostNtilesPadApprox cfg ≤ hostNtilesNextPow2 cfg`.
2. **Host-launch corollaries without `hpow2` (sitting beside `SwizzleKernel.lean`)**:
   - `threadblockSwizzle_host_discharges_swizzlePerm` (`#print_trust_assumptions`: `none`).
   - `routing_swizzle_host_discharges_routingTables` (`#print_trust_assumptions`: `none`).
   - `routing_swizzle_host_to_consumer_launch` (`#print_trust_assumptions`: ONLY A20
     `d6_fixed_allgather_gathered`).
   - `routing_swizzle_host_to_consumer_barrier_launch` (`#print_trust_assumptions`: ONLY A20
     `d6_fixed_allgather_gathered`).
   - `swizzle_host_atomic_order_independent_consumer_output` (`#print_trust_assumptions`: ONLY A20
     `d6_fixed_allgather_gathered`).
3. **Non-vacuous concrete instances without `hpow2` and dropped-`+ num_experts` negative**:
   - `demo_host_swizzle_consumer_launch_values` and `demo_host_swizzle_barrier_launch_values`
     (`demoCfg`, `hostNtilesNextPow2 demoCfg = 4`, non-identity `tiled_m = [1, 0, 2]`, exact FP16
     readback `[2, 3, 4, 10]`, zero `hpow2` premise).
   - `swizzle_host_multinode_discharge` (`multiNodeCfg`, `TP = 4, LOCAL_TP = 2`,
     `hostNtilesNextPow2 multiNodeCfg = 8`, zero `hpow2` premise).
   - `swizzle_host_two_atomic_orders_distinct_tiledM_same_output` (`swizTwoCfg`,
     `hostNtilesNextPow2 swizTwoCfg = 8`, distinct `[1, 2, 0, 3]` vs `[2, 1, 0, 3]` with identical
     outputs `[2, 3, 4, 5, 6, 14]`, zero `hpow2` premise).
   - `dropped_num_experts_violates_hpow2_and_fails`: dropping `+ num_experts` on `demoCfg` yields
     `tritonNextPowerOf2 (cdiv 4 2) = 2 < 3 = ntilesPad`, refuting `SwizzlePerm` and
     `RoutingTables`. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Swizzle
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing
open VeriTile.Bench.T04.Proofs.QuantFinalMemory

/-! ## Section 1: Host `NTILES_NEXT_POW_OF_2` definition and arithmetic bound -/

/-- Host `triton.next_power_of_2(n)` (`python/triton/__init__.py:72-82`, matching
`VeriTile.Dist.Frontend.TritonExt.Constexpr`: `0` at `0`, least power of two `≥ n` for `n > 0`;
linked to the front end's `Nat.nextPowerOfTwo` branch by `tritonNextPowerOf2_eq_nextPowerOfTwo`). -/
def tritonNextPowerOf2 (n : Nat) : Nat :=
  if n = 0 then 0 else 2 ^ Nat.clog 2 n

/-- Host over-approximation `ntiles_pad_approx = triton.cdiv(ntokens * topk, block_size) + num_experts`
(`allgather_group_gemm_fixed.py:216`, inside `sort_topk_ids_align_block_size`). -/
def hostNtilesPadApprox (cfg : RoutingConfig) : Nat :=
  Routing.cdiv (cfg.ntokens * cfg.topk) cfg.tileSizeM + cfg.numExperts

/-- Host launch constexpr `ntiles_next_pow_of_2 = triton.next_power_of_2(ntiles_pad_approx)`
passed as `NTILES_NEXT_POW_OF_2` to `threadblock_swizzle_ag_moe_kernel`
(`allgather_group_gemm_fixed.py:230, 255`). -/
def hostNtilesNextPow2 (cfg : RoutingConfig) : Nat :=
  tritonNextPowerOf2 (hostNtilesPadApprox cfg)

theorem le_tritonNextPowerOf2 (n : Nat) : n ≤ tritonNextPowerOf2 n := by
  unfold tritonNextPowerOf2
  split
  · next h => subst h; exact Nat.le_refl 0
  · exact Nat.le_pow_clog (by decide) n

theorem tritonNextPowerOf2_isPowerOfTwo {n : Nat} (hn : 0 < n) :
    Nat.isPowerOfTwo (tritonNextPowerOf2 n) := by
  unfold tritonNextPowerOf2
  rw [if_neg (Nat.ne_of_gt hn)]
  exact ⟨Nat.clog 2 n, rfl⟩

/-- `tritonNextPowerOf2 n` is the **least** power of two `≥ n` (for every `n` and `k`,
`n ≤ 2 ^ k → tritonNextPowerOf2 n ≤ 2 ^ k`). -/
theorem tritonNextPowerOf2_le_pow {n k : Nat} (h : n ≤ 2 ^ k) :
    tritonNextPowerOf2 n ≤ 2 ^ k := by
  unfold tritonNextPowerOf2
  split
  · exact Nat.zero_le _
  · exact Nat.pow_le_pow_right (by decide) ((Nat.clog_le_iff_le_pow (by decide)).mpr h)

/-- Exact evaluation helper for `tritonNextPowerOf2`: if `0 < n ≤ 2 ^ k` and either `k = 0` or
`2 ^ (k - 1) < n`, then `tritonNextPowerOf2 n = 2 ^ k`. -/
theorem tritonNextPowerOf2_eq_pow {n k : Nat} (hn : 0 < n) (hle : n ≤ 2 ^ k)
    (hgt : k = 0 ∨ 2 ^ (k - 1) < n) :
    tritonNextPowerOf2 n = 2 ^ k := by
  unfold tritonNextPowerOf2
  rw [if_neg (Nat.ne_of_gt hn)]
  congr 1
  have h1 : Nat.clog 2 n ≤ k := (Nat.clog_le_iff_le_pow (by decide)).mpr hle
  have h2 : k ≤ Nat.clog 2 n := by
    rcases hgt with rfl | hgt
    · exact Nat.zero_le _
    · by_contra hlt
      have hle' : Nat.clog 2 n ≤ k - 1 := by omega
      have hpow : n ≤ 2 ^ (k - 1) := (Nat.clog_le_iff_le_pow (by decide)).mp hle'
      omega
  omega

private def nextPowerOfTwoLoop (n : Nat) : Nat :=
  go 1 (by decide)
where
  go (power : Nat) (h : power > 0) : Nat :=
    if power < n then
      go (power * 2) (Nat.mul_pos h (by decide))
    else
      power
  termination_by n - power
  decreasing_by apply Nat.nextPowerOfTwo_dec <;> assumption

private theorem nextPowerOfTwo_eq_loop (n : Nat) :
    Nat.nextPowerOfTwo n = nextPowerOfTwoLoop n := by
  with_unfolding_all rfl

private theorem nextPowerOfTwoLoop_go_pow_eq_pow_clog (n k : Nat) (hk : k ≤ Nat.clog 2 n) :
    nextPowerOfTwoLoop.go n (2 ^ k) (Nat.pow_pos (by decide)) = 2 ^ Nat.clog 2 n := by
  unfold nextPowerOfTwoLoop.go
  split
  · next hlt =>
    have hnotle : ¬ (Nat.clog 2 n ≤ k) := by
      intro hle
      have hpow : n ≤ 2 ^ k := (Nat.clog_le_iff_le_pow (by decide)).mp hle
      omega
    have hk1 : k + 1 ≤ Nat.clog 2 n := by omega
    simpa only [← Nat.pow_succ] using nextPowerOfTwoLoop_go_pow_eq_pow_clog n (k + 1) hk1
  · next hge =>
    have hle : Nat.clog 2 n ≤ k := (Nat.clog_le_iff_le_pow (by decide)).mpr (Nat.le_of_not_lt hge)
    have heq : k = Nat.clog 2 n := by omega
    rw [heq]
termination_by Nat.clog 2 n - k
decreasing_by omega

/-- Exact agreement between `tritonNextPowerOf2` and the front end's `next_power_of_2` evaluation in
`VeriTile.Dist.Frontend.TritonExt.Constexpr` (`if n == 0 then 0 else n.toNat.nextPowerOfTwo`):
`0` at `0`, and `Nat.nextPowerOfTwo n` for every `n > 0`. -/
theorem tritonNextPowerOf2_eq_nextPowerOfTwo (n : Nat) :
    tritonNextPowerOf2 n = if n = 0 then 0 else Nat.nextPowerOfTwo n := by
  unfold tritonNextPowerOf2
  split
  · rfl
  · rw [nextPowerOfTwo_eq_loop]
    unfold nextPowerOfTwoLoop
    exact (nextPowerOfTwoLoop_go_pow_eq_pow_clog n 0 (Nat.zero_le _)).symm

theorem hostNtilesPadApprox_pos (cfg : RoutingConfig) : 0 < hostNtilesPadApprox cfg := by
  unfold hostNtilesPadApprox
  have hE := cfg.posExperts
  omega

/-- Exact identity between `sort_topk_ids_align_block_size`'s `ntiles_pad_approx` and the
dispatcher's `numBlockM = cdiv(M, BLOCK_SIZE_M) + num_experts - 1`:
`ntiles_pad_approx = cdiv M BM + E = numBlockM + 1`. -/
theorem hostNtilesPadApprox_eq_numBlockM_add_one (cfg : RoutingConfig) :
    hostNtilesPadApprox cfg = cfg.numBlockM + 1 := by
  unfold hostNtilesPadApprox RoutingConfig.numBlockM RoutingConfig.ntokens RoutingConfig.M
  have hE := cfg.posExperts
  omega

theorem hostNtilesPadApprox_le_hostNtilesNextPow2 (cfg : RoutingConfig) :
    hostNtilesPadApprox cfg ≤ hostNtilesNextPow2 cfg :=
  le_tritonNextPowerOf2 (hostNtilesPadApprox cfg)

theorem hostNtilesNextPow2_isPowerOfTwo (cfg : RoutingConfig) :
    Nat.isPowerOfTwo (hostNtilesNextPow2 cfg) :=
  tritonNextPowerOf2_isPowerOfTwo (hostNtilesPadApprox_pos cfg)

/-- The host launch's `NTILES_NEXT_POW_OF_2` is at least `cdiv M BM + E = numBlockM + 1`. -/
theorem numBlockM_add_one_le_hostNtilesNextPow2 (cfg : RoutingConfig) :
    cfg.numBlockM + 1 ≤ hostNtilesNextPow2 cfg := by
  rw [← hostNtilesPadApprox_eq_numBlockM_add_one cfg]
  exact hostNtilesPadApprox_le_hostNtilesNextPow2 cfg

/-- Strict bound: `ntilesPad cfg topkIds < hostNtilesNextPow2 cfg` for every valid `topkIds`. -/
theorem ntilesPad_lt_hostNtilesNextPow2 (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (hvalid : ValidTopkIds cfg topkIds) :
    ntilesPad cfg topkIds < hostNtilesNextPow2 cfg := by
  have h1 : ntilesPad cfg topkIds ≤ cfg.numBlockM := ntilesPad_le_numBlockM cfg topkIds hvalid
  have h2 : cfg.numBlockM + 1 ≤ hostNtilesNextPow2 cfg :=
    numBlockM_add_one_le_hostNtilesNextPow2 cfg
  omega

/-- **Host `hpow2` discharge**: for every `ValidTopkIds`, the host launch argument
`triton.next_power_of_2(cdiv(ntokens * topk, block_size) + num_experts)` satisfies
`ntilesPad cfg topkIds ≤ hostNtilesNextPow2 cfg` (combining `ntilesPad_le_numBlockM` with
`numBlockM_add_one_le_hostNtilesNextPow2`). -/
theorem ntilesPad_le_hostNtilesNextPow2 (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (hvalid : ValidTopkIds cfg topkIds) :
    ntilesPad cfg topkIds ≤ hostNtilesNextPow2 cfg :=
  Nat.le_of_lt (ntilesPad_lt_hostNtilesNextPow2 cfg topkIds hvalid)

#axiomsClean le_tritonNextPowerOf2
#axiomsClean tritonNextPowerOf2_isPowerOfTwo
#axiomsClean tritonNextPowerOf2_eq_nextPowerOfTwo
#axiomsClean hostNtilesPadApprox_eq_numBlockM_add_one
#axiomsClean hostNtilesNextPow2_isPowerOfTwo
#axiomsClean numBlockM_add_one_le_hostNtilesNextPow2
#axiomsClean ntilesPad_lt_hostNtilesNextPow2
#axiomsClean ntilesPad_le_hostNtilesNextPow2

/--
info: Trust assumptions used by tritonNextPowerOf2_eq_nextPowerOfTwo:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonNextPowerOf2_eq_nextPowerOfTwo

/--
info: Trust assumptions used by numBlockM_add_one_le_hostNtilesNextPow2:
  none
-/
#guard_msgs in
#print_trust_assumptions numBlockM_add_one_le_hostNtilesNextPow2

/--
info: Trust assumptions used by ntilesPad_le_hostNtilesNextPow2:
  none
-/
#guard_msgs in
#print_trust_assumptions ntilesPad_le_hostNtilesNextPow2

/-! ## Section 2: Host-launch corollaries without `hpow2` (beside `SwizzleKernel.lean`) -/

/-- Host-launch corollary of `threadblockSwizzle_discharges_swizzlePerm` **without `hpow2`**:
instantiates `NTILES_NEXT_POW_OF_2 := hostNtilesNextPow2 cfg` (`allgather_group_gemm_fixed.py:216, 230, 255`)
and discharges `hpow2` internally via `ntilesPad_le_hostNtilesNextPow2`. Zero extra trust
assumptions. -/
theorem threadblockSwizzle_host_discharges_swizzlePerm
    (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (rank localTpSize : Nat) (stale : SwizzleStale)
    (schedSwiz : List (Fin (ntilesFrom cfg (countBucket cfg topkIds))))
    (hvalid : ValidTopkIds cfg topkIds)
    (hrank : rank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hSched : IsAtomicSchedule (ntilesFrom cfg (countBucket cfg topkIds)) schedSwiz) :
    let out := runThreadblockSwizzle cfg (countBucket cfg topkIds) rank localTpSize
      (hostNtilesNextPow2 cfg) stale schedSwiz
    out.ntiles = ntilesPad cfg topkIds ∧
    out.ntiles ≤ cfg.numBlockM ∧
    SwizzlePerm (ntilesPad cfg topkIds) (preExpertOfTile cfg topkIds) out.tiledM out.expertIds ∧
    (∀ pm < out.ntiles,
      0 ≤ out.segmentStart pm ∧ out.segmentStart pm ≤ out.segmentEnd pm ∧
      out.segmentEnd pm < (cfg.tpSize : Int)) ∧
    (∀ pm < out.ntiles, out.expertIds pm = (preExpertOfTile cfg topkIds pm : Int)) :=
  threadblockSwizzle_discharges_swizzlePerm cfg topkIds rank localTpSize
    (hostNtilesNextPow2 cfg) stale schedSwiz hvalid hrank hposL hdvd
    (ntilesPad_le_hostNtilesNextPow2 cfg topkIds hvalid) hSched

/-- Host-launch corollary of `routing_swizzle_discharges_routingTables` **without `hpow2`**:
discharges `RoutingTables` with `NTILES_NEXT_POW_OF_2 := hostNtilesNextPow2 cfg` and zero trust
assumptions. -/
theorem routing_swizzle_host_discharges_routingTables
    (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (rank localTpSize : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1)))
    (hvalid : ValidTopkIds cfg topkIds)
    (hrank : rank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1) schedSwiz) :
    let res := runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz rank localTpSize
      (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz
    res.2.ntiles = ntilesPad cfg topkIds ∧
    RoutingTables cfg.M cfg.tileSizeM res.2.ntiles cfg.numBlockM
      res.2.tiledM res.1 res.2.expertIds topkIds :=
  routing_swizzle_discharges_routingTables cfg topkIds staleSorted staleSwiz rank localTpSize
    (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz hvalid hrank hposL hdvd
    (ntilesPad_le_hostNtilesNextPow2 cfg topkIds hvalid) hHist hScatter hSwiz

/-- Host-launch corollary of `routing_swizzle_to_consumer_launch` **without `hpow2`**:
sits **beside** signed `Consumer.consumer_launch` and `SwizzleKernel.routing_swizzle_to_consumer_launch`,
instantiating `NTILES_NEXT_POW_OF_2 := hostNtilesNextPow2 cfg` and carrying ONLY A20
`d6_fixed_allgather_gathered`. -/
theorem routing_swizzle_host_to_consumer_launch (σ₀ : DistState) (rank : Rank)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (a b c sorted experts tiled ntiles : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat) (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (swizRank localTpSize : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hvalid : ValidTopkIds cfg topkIds)
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1) schedSwiz)
    (hsorted_mem : tbl (σ₀.view (gridAgent rank 0)) sorted =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz).1)
    (htiled_mem : tbl (σ₀.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz).2.tiledM)
    (hexperts_mem : tbl (σ₀.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz).2.expertIds)
    (hntp_mem : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 =
      ((runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz).2.ntiles : Int))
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
    CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ :=
  routing_swizzle_to_consumer_launch σ₀ rank cfg K bk posBk a b c sorted experts tiled ntiles
    BN G N sam sak sbe sbk sbn scm scn topkIds staleSorted staleSwiz swizRank localTpSize
    (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz x r symm reach w
    hvalid hswizRank hposL hdvd (ntilesPad_le_hostNtilesNextPow2 cfg topkIds hvalid)
    hHist hScatter hSwiz hsorted_mem htiled_mem hexperts_mem hntp_mem host bufs hgrid hgather gsrc

/-- Host-launch corollary of `routing_swizzle_to_consumer_barrier_launch` **without `hpow2`**:
sits **beside** `Consumer.consumer_barrier_launch` and
`SwizzleKernel.routing_swizzle_to_consumer_barrier_launch`, instantiating
`NTILES_NEXT_POW_OF_2 := hostNtilesNextPow2 cfg` and carrying ONLY A20
`d6_fixed_allgather_gathered`. -/
theorem routing_swizzle_host_to_consumer_barrier_launch (σ₀ : DistState) (rank : Rank)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat) (staleSorted : Nat → Int) (staleSwiz : SwizzleStale)
    (swizRank localTpSize : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hvalid : ValidTopkIds cfg topkIds)
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize)
    (hdvd : localTpSize ∣ cfg.tpSize)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted schedHist schedScatter).1) schedSwiz)
    (hsorted_mem : tbl (σ₀.view (gridAgent rank 0)) sorted =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz).1)
    (htiled_mem : tbl (σ₀.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz).2.tiledM)
    (hexperts_mem : tbl (σ₀.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz).2.expertIds)
    (hntp_mem : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 =
      ((runRoutingAndSwizzle cfg topkIds staleSorted staleSwiz swizRank localTpSize
        (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz).2.ntiles : Int))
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
    CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ :=
  routing_swizzle_to_consumer_barrier_launch σ₀ rank cfg K bk posBk a b c bar sorted experts tiled
    segS segE ntiles BN G N sam sak sbe sbk sbn scm scn topkIds staleSorted staleSwiz swizRank
    localTpSize (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz x r symm reach w
    hvalid hswizRank hposL hdvd (ntilesPad_le_hostNtilesNextPow2 cfg topkIds hvalid)
    hHist hScatter hSwiz hsorted_mem htiled_mem hexperts_mem hntp_mem host bufs hgrid hgather gsrc

/-- Host-launch corollary of `swizzle_atomic_order_independent_consumer_output` **without `hpow2`**:
sits beside `SwizzleKernel.swizzle_atomic_order_independent_consumer_output`, carrying ONLY A20
`d6_fixed_allgather_gathered`. -/
theorem swizzle_host_atomic_order_independent_consumer_output
    (σ₁ σ₂ : DistState) (rank : Rank)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (a b c sorted experts tiled ntiles : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (topkIds : Nat → Nat)
    (staleSorted₁ staleSorted₂ : Nat → Int)
    (staleSwiz₁ staleSwiz₂ : SwizzleStale)
    (swizRank₁ swizRank₂ localTpSize : Nat)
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
    (hHist₁ : IsAtomicSchedule cfg.M schedHist₁) (hScatter₁ : IsAtomicSchedule cfg.M schedScatter₁)
    (hHist₂ : IsAtomicSchedule cfg.M schedHist₂) (hScatter₂ : IsAtomicSchedule cfg.M schedScatter₂)
    (hSwiz₁ : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted₁ schedHist₁ schedScatter₁).1) schedSwiz₁)
    (hSwiz₂ : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg topkIds staleSorted₂ schedHist₂ schedScatter₂).1) schedSwiz₂)
    (hsorted₁ : tbl (σ₁.view (gridAgent rank 0)) sorted =
      (runRoutingAndSwizzle cfg topkIds staleSorted₁ staleSwiz₁ swizRank₁ localTpSize
        (hostNtilesNextPow2 cfg) schedHist₁ schedScatter₁ schedSwiz₁).1)
    (htiled₁ : tbl (σ₁.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzle cfg topkIds staleSorted₁ staleSwiz₁ swizRank₁ localTpSize
        (hostNtilesNextPow2 cfg) schedHist₁ schedScatter₁ schedSwiz₁).2.tiledM)
    (hexperts₁ : tbl (σ₁.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzle cfg topkIds staleSorted₁ staleSwiz₁ swizRank₁ localTpSize
        (hostNtilesNextPow2 cfg) schedHist₁ schedScatter₁ schedSwiz₁).2.expertIds)
    (hntp₁ : tbl (σ₁.view (gridAgent rank 0)) ntiles 0 =
      ((runRoutingAndSwizzle cfg topkIds staleSorted₁ staleSwiz₁ swizRank₁ localTpSize
        (hostNtilesNextPow2 cfg) schedHist₁ schedScatter₁ schedSwiz₁).2.ntiles : Int))
    (hsorted₂ : tbl (σ₂.view (gridAgent rank 0)) sorted =
      (runRoutingAndSwizzle cfg topkIds staleSorted₂ staleSwiz₂ swizRank₂ localTpSize
        (hostNtilesNextPow2 cfg) schedHist₂ schedScatter₂ schedSwiz₂).1)
    (htiled₂ : tbl (σ₂.view (gridAgent rank 0)) tiled =
      (runRoutingAndSwizzle cfg topkIds staleSorted₂ staleSwiz₂ swizRank₂ localTpSize
        (hostNtilesNextPow2 cfg) schedHist₂ schedScatter₂ schedSwiz₂).2.tiledM)
    (hexperts₂ : tbl (σ₂.view (gridAgent rank 0)) experts =
      (runRoutingAndSwizzle cfg topkIds staleSorted₂ staleSwiz₂ swizRank₂ localTpSize
        (hostNtilesNextPow2 cfg) schedHist₂ schedScatter₂ schedSwiz₂).2.expertIds)
    (hntp₂ : tbl (σ₂.view (gridAgent rank 0)) ntiles 0 =
      ((runRoutingAndSwizzle cfg topkIds staleSorted₂ staleSwiz₂ swizRank₂ localTpSize
        (hostNtilesNextPow2 cfg) schedHist₂ schedScatter₂ schedSwiz₂).2.ntiles : Int))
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
        f₂.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ :=
  swizzle_atomic_order_independent_consumer_output σ₁ σ₂ rank cfg K bk posBk a b c sorted experts
    tiled ntiles BN G N sam sak sbe sbk sbn scm scn topkIds staleSorted₁ staleSorted₂ staleSwiz₁
    staleSwiz₂ swizRank₁ swizRank₂ localTpSize (hostNtilesNextPow2 cfg) schedHist₁ schedScatter₁
    schedHist₂ schedScatter₂ schedSwiz₁ schedSwiz₂ x r symm reach w hvalid hswizRank₁ hswizRank₂
    hposL hdvd (ntilesPad_le_hostNtilesNextPow2 cfg topkIds hvalid) hHist₁ hScatter₁ hHist₂
    hScatter₂ hSwiz₁ hSwiz₂ hsorted₁ htiled₁ hexperts₁ hntp₁ hsorted₂ htiled₂ hexperts₂ hntp₂
    hweights host bufs hgrid₁ hgrid₂ hgather₁ hgather₂ gsrc

#axiomsClean threadblockSwizzle_host_discharges_swizzlePerm
#axiomsClean routing_swizzle_host_discharges_routingTables
#axiomsClean routing_swizzle_host_to_consumer_launch
#axiomsClean routing_swizzle_host_to_consumer_barrier_launch
#axiomsClean swizzle_host_atomic_order_independent_consumer_output

/--
info: Trust assumptions used by threadblockSwizzle_host_discharges_swizzlePerm:
  none
-/
#guard_msgs in
#print_trust_assumptions threadblockSwizzle_host_discharges_swizzlePerm

/--
info: Trust assumptions used by routing_swizzle_host_discharges_routingTables:
  none
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_host_discharges_routingTables

/--
info: Trust assumptions used by routing_swizzle_host_to_consumer_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_host_to_consumer_launch

/--
info: Trust assumptions used by routing_swizzle_host_to_consumer_barrier_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_swizzle_host_to_consumer_barrier_launch

/--
info: Trust assumptions used by swizzle_host_atomic_order_independent_consumer_output:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions swizzle_host_atomic_order_independent_consumer_output

/-! ## Section 3: Non-vacuous concrete instances without `hpow2` & dropped-`+ num_experts` negative -/

private theorem tbl_swizBlockState_sorted' (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) :
    tbl (swizBlockState np aFn bFn s sw) sortedR = s := by
  funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, swizBlockState,
    swizMemOf, sortedR, tiledR]

private theorem tbl_swizBlockState_tiled' (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) :
    tbl (swizBlockState np aFn bFn s sw) tiledR = sw.tiledM := by
  funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, swizBlockState,
    swizMemOf, tiledR]

private theorem tbl_swizBlockState_experts' (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) :
    tbl (swizBlockState np aFn bFn s sw) expertsR = sw.expertIds := by
  funext o; simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, swizBlockState,
    swizMemOf, expertsR, tiledR, sortedR]

private theorem tbl_swizBlockState_ntiles' (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) :
    tbl (swizBlockState np aFn bFn s sw) ntilesR 0 = (sw.ntiles : Int) := by
  simp [tbl, BlockState.readMemValue, BlockState.readMemTyped, swizBlockState,
    swizMemOf, ntilesR, expertsR, tiledR, sortedR]

private theorem memVal_swizBlockState_a' (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) (o : Nat) :
    memVal (swizBlockState np aFn bFn s sw) ⟨"a"⟩ o = aFn o := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, swizBlockState, swizMemOf]; rfl

private theorem memVal_swizBlockState_b' (np : Nat) (aFn bFn : Nat → ℝ) (s : Nat → Int)
    (sw : SwizzleOutputs) (o : Nat) :
    memVal (swizBlockState np aFn bFn s sw) ⟨"b"⟩ o = bFn o := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, swizBlockState, swizMemOf]; rfl

theorem demo_hostNtilesNextPow2_eq : hostNtilesNextPow2 demoCfg = 4 := by
  have ha : hostNtilesPadApprox demoCfg = 4 := by decide
  unfold hostNtilesNextPow2
  rw [ha]
  exact tritonNextPowerOf2_eq_pow (k := 2) (by decide) (by decide) (Or.inr (by decide))

theorem swizTwo_hostNtilesNextPow2_eq : hostNtilesNextPow2 swizTwoCfg = 8 := by
  have ha : hostNtilesPadApprox swizTwoCfg = 5 := by decide
  unfold hostNtilesNextPow2
  rw [ha]
  exact tritonNextPowerOf2_eq_pow (k := 3) (by decide) (by decide) (Or.inr (by decide))

theorem multiNode_hostNtilesNextPow2_eq : hostNtilesNextPow2 multiNodeCfg = 8 := by
  have ha : hostNtilesPadApprox multiNodeCfg = 6 := by decide
  unfold hostNtilesNextPow2
  rw [ha]
  exact tritonNextPowerOf2_eq_pow (k := 3) (by decide) (by decide) (Or.inr (by decide))

/-- Part 1 + Part 2 output on `demoCfg` at `rank = 1`, `LOCAL_TP_SIZE = 2`, using the host formula
`hostNtilesNextPow2 demoCfg` (`= 4`). -/
def demoHostSwizRes : (Nat → Int) × SwizzleOutputs :=
  runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2
    (hostNtilesNextPow2 demoCfg) demoSchedA demoSchedA demoSwizSched

theorem demoHostSwizRes_eq_demoSwizRes : demoHostSwizRes = demoSwizRes := by
  unfold demoHostSwizRes demoSwizRes
  rw [demo_hostNtilesNextPow2_eq]

/-- **Concrete consumer-launch witness on `demoCfg` derived via `routing_swizzle_host_to_consumer_launch`
with ZERO `hpow2` premise**: non-identity `tiled_m = [1, 0, 2]`, `ntiles = 3`, exact FP16 readback
`c = [2, 3, 4, 10]`, carrying ONLY A20 `d6_fixed_allgather_gathered`. -/
theorem demo_host_swizzle_consumer_launch_values
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let st := swizBlockState 3 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      demoHostSwizRes.1 demoHostSwizRes.2
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 demoShape.bk 1
      demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0 (3 * ((1 + 1 - 1) / 1)) symm reach w
    demoHostSwizRes.2.tiledM 0 = 1 ∧ demoHostSwizRes.2.tiledM 1 = 0 ∧ demoHostSwizRes.2.tiledM 2 = 2 ∧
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
    routing_swizzle_host_to_consumer_launch (DistState.single st) 0 demoCfg 1 1 Nat.one_pos
      ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1
      demoTopkIds demoStale demoSwizStale 1 2 demoSchedA demoSchedA demoSwizSched
      x pe0' symm reach w
      demoTopkIds_valid (by decide) (by decide) (by decide)
      demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
      (by rw [htbl, tbl_swizBlockState_sorted']; rfl)
      (by rw [htbl, tbl_swizBlockState_tiled']; rfl)
      (by rw [htbl, tbl_swizBlockState_experts']; rfl)
      (by rw [htbl, tbl_swizBlockState_ntiles']; rfl)
      ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
      ⟨by
        intro r hr
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
        rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
       by decide⟩
      (fun _ _ => by change 3 = demoCfg.numBlockM * ((1 + 1 - 1) / 1); decide)
      (by rw [bufOf_congr (hv 0)]; exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0' _)
      gsrc
  have hvals : demoHostSwizRes.2.tiledM 0 = 1 ∧ demoHostSwizRes.2.tiledM 1 = 0 ∧
      demoHostSwizRes.2.tiledM 2 = 2 := by
    rw [demoHostSwizRes_eq_demoSwizRes]
    exact ⟨demoSwizRes_vals.2.1, demoSwizRes_vals.2.2.1, demoSwizRes_vals.2.2.2.1⟩
  refine ⟨hvals.1, hvals.2.1, hvals.2.2, hS, hD, hComp, fun s f hrf hdf => ?_⟩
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
    · simp [st, bufOf, memVal_swizBlockState_a', Shape.tokenRow, RoutingConfig.toShape, demoCfg]
    · simp [st, wOf, memVal_swizBlockState_b']
  refine ⟨?_, ?_, ?_, ?_⟩
  · have := hcell ⟨0, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
  · have := hcell ⟨1, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
  · have := hcell ⟨2, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this
  · have := hcell ⟨3, by decide⟩ 0 (by decide); rw [hval] at this; norm_num [demoTopkIds] at this; exact this

/-- **Concrete `barrierLaunch` witness on `demoCfg` derived via
`routing_swizzle_host_to_consumer_barrier_launch` with ZERO `hpow2` premise**, carrying ONLY A20
`d6_fixed_allgather_gathered`. -/
theorem demo_host_swizzle_barrier_launch_values
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let st := swizBlockState 3 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      demoHostSwizRes.1 demoHostSwizRes.2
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
    routing_swizzle_host_to_consumer_barrier_launch (DistState.single st) 0 demoCfg 1 1 Nat.one_pos
      ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
      1 1 1 1 1 1 1 1 1 1
      demoTopkIds demoStale demoSwizStale 1 2 demoSchedA demoSchedA demoSwizSched
      x pe0' symm reach w
      demoTopkIds_valid (by decide) (by decide) (by decide)
      demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
      (by rw [htbl, tbl_swizBlockState_sorted']; rfl)
      (by rw [htbl, tbl_swizBlockState_tiled']; rfl)
      (by rw [htbl, tbl_swizBlockState_experts']; rfl)
      (by rw [htbl, tbl_swizBlockState_ntiles']; rfl)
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

/-- **Multi-node discharge without `hpow2`**: `TP = 4, LOCAL_TP = 2, rank = 3`, with
`hostNtilesNextPow2 multiNodeCfg = 8`, discharging `SwizzlePerm`, `ntiles = 4 ≤ 5 = numBlockM`,
and `RoutingTables` with zero trust assumptions. -/
theorem swizzle_host_multinode_discharge :
    let schedP1 := List.finRange multiNodeCfg.M
    let schedP2 := List.finRange (ntilesFrom multiNodeCfg
      (runCalcSortedGatherIndex multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1).1)
    let res := runRoutingAndSwizzle multiNodeCfg multiNodeTopkIds demoStale demoSwizStale 3 2
      (hostNtilesNextPow2 multiNodeCfg) schedP1 schedP1 schedP2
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
    routing_swizzle_host_discharges_routingTables multiNodeCfg multiNodeTopkIds demoStale
      demoSwizStale 3 2 schedP1 schedP1 schedP2 multiNodeTopkIds_valid (by decide) (by decide)
      (by decide) hP1 hP1 hP2
  have hnt_eq4 : res.2.ntiles = 4 := hnt.trans hnt4
  obtain ⟨hcnt, -, -⟩ :=
    calcSortedGatherIndex_order_independent multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1
      multiNodeTopkIds_valid hP1 hP1
  have hhist_eq : (runCalcSortedGatherIndex multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1).1 =
      countBucket multiNodeCfg multiNodeTopkIds := funext fun r => funext fun e => hcnt r e
  have hswiz : SwizzlePerm 4 (preExpertOfTile multiNodeCfg multiNodeTopkIds)
      res.2.tiledM res.2.expertIds := by
    have hsw := threadblockSwizzle_host_discharges_swizzlePerm multiNodeCfg multiNodeTopkIds 3 2
      demoSwizStale (List.finRange _) multiNodeTopkIds_valid (by decide) (by decide) (by decide)
      ⟨List.nodup_finRange _, fun t => List.mem_finRange t⟩
    rw [hnt4] at hsw
    have hres_eq : res.2 = runThreadblockSwizzle multiNodeCfg (countBucket multiNodeCfg multiNodeTopkIds)
        3 2 (hostNtilesNextPow2 multiNodeCfg) demoSwizStale (List.finRange _) := by
      change runThreadblockSwizzle multiNodeCfg _ 3 2 (hostNtilesNextPow2 multiNodeCfg)
        demoSwizStale (List.finRange _) = _
      generalize h1 : (runCalcSortedGatherIndex multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1).1 = hh
      rw [h1] at hhist_eq
      subst hhist_eq
      rfl
    rw [hres_eq]
    exact hsw.2.2.1
  rw [hnt_eq4] at hrt
  exact ⟨hnt_eq4, hswiz, hrt⟩

/-- Two distinct swizzle atomic schedules on `swizTwoCfg` under the real host launch parameter
`hostNtilesNextPow2 swizTwoCfg = 8` (`triton.next_power_of_2(cdiv(6, 2) + 2) = 8`). -/
def swizTwoHostResA : (Nat → Int) × SwizzleOutputs :=
  runRoutingAndSwizzle swizTwoCfg swizTwoTopkIds demoStale demoSwizStale 1 2
    (hostNtilesNextPow2 swizTwoCfg) swizTwoPart1Sched swizTwoPart1Sched swizTwoSchedA

def swizTwoHostResB : (Nat → Int) × SwizzleOutputs :=
  runRoutingAndSwizzle swizTwoCfg swizTwoTopkIds demoStale demoSwizStale 1 2
    (hostNtilesNextPow2 swizTwoCfg) swizTwoPart1Sched swizTwoPart1Sched swizTwoSchedB

theorem swizTwoHostResA_vals :
    swizTwoHostResA.2.ntiles = 4 ∧
    swizTwoHostResA.2.tiledM 0 = 1 ∧ swizTwoHostResA.2.tiledM 1 = 2 ∧
    swizTwoHostResA.2.tiledM 2 = 0 ∧ swizTwoHostResA.2.tiledM 3 = 3 := by
  unfold swizTwoHostResA
  rw [swizTwo_hostNtilesNextPow2_eq]
  decide

theorem swizTwoHostResB_vals :
    swizTwoHostResB.2.ntiles = 4 ∧
    swizTwoHostResB.2.tiledM 0 = 2 ∧ swizTwoHostResB.2.tiledM 1 = 1 ∧
    swizTwoHostResB.2.tiledM 2 = 0 ∧ swizTwoHostResB.2.tiledM 3 = 3 := by
  unfold swizTwoHostResB
  rw [swizTwo_hostNtilesNextPow2_eq]
  decide

theorem swizTwoHostTiledM_ne : swizTwoHostResA.2.tiledM ≠ swizTwoHostResB.2.tiledM := by
  intro h
  have h0 := congrFun h 0
  rw [swizTwoHostResA_vals.2.1, swizTwoHostResB_vals.2.1] at h0
  omega

/-- **Two distinct swizzle atomic schedules on `swizTwoCfg` under `hostNtilesNextPow2 swizTwoCfg = 8`
with ZERO `hpow2` premise**: distinct `[1, 2, 0, 3]` vs `[2, 1, 0, 3]` both yield DRF, completion,
and identical FP16 outputs `[2, 3, 4, 5, 6, 14]`, carrying ONLY A20 `d6_fixed_allgather_gathered`. -/
theorem swizzle_host_two_atomic_orders_distinct_tiledM_same_output
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let stA := swizBlockState 4 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      swizTwoHostResA.1 swizTwoHostResA.2
    let stB := swizBlockState 4 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      swizTwoHostResB.1 swizTwoHostResB.2
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 swizTwoShape.bk 1
      swizTwoShape.topk swizTwoShape.M 1 swizTwoShape.K 1 1 1 1 1 1 1 0 (4 * ((1 + 1 - 1) / 1))
      symm reach w
    swizTwoHostResA.2.tiledM ≠ swizTwoHostResB.2.tiledM ∧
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
    funext i j; simp [stA, stB, bufOf, memVal_swizBlockState_a']
  have hwAB : wOf ((DistState.single stA).view (gridAgent 0 0)) ⟨"b"⟩ 1 1 1 =
      wOf ((DistState.single stB).view (gridAgent 0 0)) ⟨"b"⟩ 1 1 1 := by
    rw [wOf_congr (hvA 0), wOf_congr (hvB 0)]
    funext e k n; simp [stA, stB, wOf, memVal_swizBlockState_b']
  obtain ⟨-, hDA, -, hImplA, -, hCA⟩ :=
    routing_swizzle_host_to_consumer_launch (DistState.single stA) 0 swizTwoCfg 1 1 Nat.one_pos
      ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1
      swizTwoTopkIds demoStale demoSwizStale 1 2 swizTwoPart1Sched swizTwoPart1Sched swizTwoSchedA
      x pe0' symm reach w
      swizTwoTopkIds_valid (by decide) (by decide) (by decide)
      swizTwoPart1Sched_isAtomic swizTwoPart1Sched_isAtomic swizTwoSchedA_isAtomic
      (by rw [htblA, tbl_swizBlockState_sorted']; rfl)
      (by rw [htblA, tbl_swizBlockState_tiled']; rfl)
      (by rw [htblA, tbl_swizBlockState_experts']; rfl)
      (by rw [htblA, tbl_swizBlockState_ntiles']; rfl)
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
    routing_swizzle_host_to_consumer_launch (DistState.single stB) 0 swizTwoCfg 1 1 Nat.one_pos
      ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1
      swizTwoTopkIds demoStale demoSwizStale 1 2 swizTwoPart1Sched swizTwoPart1Sched swizTwoSchedB
      x pe0' symm reach w
      swizTwoTopkIds_valid (by decide) (by decide) (by decide)
      swizTwoPart1Sched_isAtomic swizTwoPart1Sched_isAtomic swizTwoSchedB_isAtomic
      (by rw [htblB, tbl_swizBlockState_sorted']; rfl)
      (by rw [htblB, tbl_swizBlockState_tiled']; rfl)
      (by rw [htblB, tbl_swizBlockState_experts']; rfl)
      (by rw [htblB, tbl_swizBlockState_ntiles']; rfl)
      ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
      ⟨by
        intro r hr
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
        rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
       by decide⟩
      (fun _ _ => by change 4 = swizTwoCfg.numBlockM * ((1 + 1 - 1) / 1); decide)
      (by rw [bufOf_congr (hvB 0), ← hbufAB]; exact gathered_of_buf (swizTwoCfg.toShape 1 1 Nat.one_pos) pe0' _)
      gsrc
  refine ⟨swizTwoHostTiledM_ne, hDA, hCA, hDB, hCB, fun sA fA hrA hdA sB fB hrB hdB => ?_⟩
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
    · simp [stA, bufOf, memVal_swizBlockState_a', Shape.tokenRow, RoutingConfig.toShape, swizTwoCfg]
    · simp [stA, wOf, memVal_swizBlockState_b']
  refine ⟨?_, ?_, fun t => ?_⟩
  · have := hcellA ⟨0, by decide⟩ 0 (by decide); rw [hvalA] at this; norm_num [swizTwoTopkIds] at this; exact this
  · have := hcellA ⟨5, by decide⟩ 0 (by decide); rw [hvalA] at this; norm_num [swizTwoTopkIds] at this; exact this
  · have hA := hcellA ⟨t.val, t.isLt⟩ 0 (by decide)
    have hB := hcellB ⟨t.val, t.isLt⟩ 0 (by decide)
    simp only [Nat.mul_one, Nat.add_zero] at hA hB
    rw [hA, hB, hwAB]

/-- **Load-bearing negative for `+ num_experts` in `hostNtilesPadApprox`**: dropping `+ num_experts`
on `demoCfg` yields `triton.next_power_of_2(cdiv(4, 2)) = 2 < 3 = ntilesPad demoCfg demoTopkIds`,
violating `hpow2` and refuting both `SwizzlePerm` and `RoutingTables` with zero trust assumptions. -/
theorem dropped_num_experts_violates_hpow2_and_fails :
    let dropped := tritonNextPowerOf2 (Routing.cdiv (demoCfg.ntokens * demoCfg.topk) demoCfg.tileSizeM)
    let resBad := runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2 dropped
      demoSchedA demoSchedA demoSwizSched
    dropped = 2 ∧
    ¬ (ntilesPad demoCfg demoTopkIds ≤ dropped) ∧
    ¬ SwizzlePerm 3 (preExpertOfTile demoCfg demoTopkIds) resBad.2.tiledM resBad.2.expertIds ∧
    ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
        resBad.2.tiledM resBad.1 resBad.2.expertIds demoTopkIds := by
  intro dropped resBad
  have hd : dropped = 2 := by
    have hc : Routing.cdiv (demoCfg.ntokens * demoCfg.topk) demoCfg.tileSizeM = 2 := by decide
    change tritonNextPowerOf2 (Routing.cdiv (demoCfg.ntokens * demoCfg.topk) demoCfg.tileSizeM) = 2
    rw [hc]
    exact tritonNextPowerOf2_eq_pow (k := 1) (by decide) (by decide) (Or.inr (by decide))
  have hnotle : ¬ (ntilesPad demoCfg demoTopkIds ≤ dropped) := by
    rw [demo_ntilesPad_eq, hd]
    decide
  have hfail := truncated_ntiles_pow2_fails
  dsimp only at hfail
  have hres : resBad = runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2 2
      demoSchedA demoSchedA demoSwizSched := by
    change runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2 dropped
      demoSchedA demoSchedA demoSwizSched = _
    rw [hd]
  rw [hres]
  exact ⟨hd, hnotle, hfail.2.1, hfail.2.2⟩

#axiomsClean demo_host_swizzle_consumer_launch_values
#axiomsClean demo_host_swizzle_barrier_launch_values
#axiomsClean swizzle_host_multinode_discharge
#axiomsClean swizzle_host_two_atomic_orders_distinct_tiledM_same_output
#axiomsClean dropped_num_experts_violates_hpow2_and_fails

/--
info: Trust assumptions used by demo_host_swizzle_consumer_launch_values:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_host_swizzle_consumer_launch_values

/--
info: Trust assumptions used by demo_host_swizzle_barrier_launch_values:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_host_swizzle_barrier_launch_values

/--
info: Trust assumptions used by swizzle_host_multinode_discharge:
  none
-/
#guard_msgs in
#print_trust_assumptions swizzle_host_multinode_discharge

/--
info: Trust assumptions used by swizzle_host_two_atomic_orders_distinct_tiledM_same_output:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions swizzle_host_two_atomic_orders_distinct_tiledM_same_output

/--
info: Trust assumptions used by dropped_num_experts_violates_hpow2_and_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions dropped_num_experts_violates_hpow2_and_fails

end VeriTile.Bench.MoeAGGroupGemm.Swizzle
