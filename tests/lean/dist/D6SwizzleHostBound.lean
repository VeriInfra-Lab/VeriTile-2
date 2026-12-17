import bench.dist.moe.allgather_group_gemm.Proofs.SwizzleHostBound
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D6 host-launch `hpow2` discharge (#1969, #1446 follow-up)

Uses only public exports (zero `open private`) of
`bench.dist.moe.allgather_group_gemm.Proofs.SwizzleHostBound`. Closed client checks covering:

1. `swizzle_host_bound_and_routingTables_instance`: confirms `hostNtilesNextPow2` on `demoCfg`
   (`= 4`), `swizTwoCfg` (`= 8`), and `multiNodeCfg` (`= 8`), and discharges `SwizzlePerm`,
   `ntiles`, and `RoutingTables` via `routing_swizzle_host_discharges_routingTables` and
   `swizzle_host_multinode_discharge` with **zero `hpow2` premise** and zero trust assumptions.
2. `swizzle_host_demo_consumer_and_barrier_instance`: plugs Part 1 + Part 2 under
   `hostNtilesNextPow2 demoCfg` (`demoHostSwizRes`, non-identity `tiled_m = [1, 0, 2]`,
   `ntiles = 3`) into BOTH signed `consumerLaunch` (exact FP16 readback `[2, 3, 4, 10]`) AND
   post-#1432 `barrierLaunch` via `routing_swizzle_host_to_consumer_launch` and
   `routing_swizzle_host_to_consumer_barrier_launch` with **zero `hpow2` premise** and ONLY A20
   `d6_fixed_allgather_gathered`.
3. `swizzle_host_two_atomic_orders_instance`: two provably distinct swizzle `atomic_add` schedules
   on `swizTwoCfg` under `hostNtilesNextPow2 swizTwoCfg = 8` produce distinct `[1, 2, 0, 3]` vs
   `[2, 1, 0, 3]` that both yield DRF, completion, and identical FP16 outputs (`c[0] = 2`,
   `c[5] = 14`, all 6 cells equal), with **zero `hpow2` premise** and ONLY A20
   `d6_fixed_allgather_gathered`.
4. `swizzle_host_dropped_num_experts_negative_instance`: dropping `+ num_experts` from
   `hostNtilesPadApprox` on `demoCfg` yields `2 < 3 = ntilesPad` and refutes both `SwizzlePerm`
   and `RoutingTables`, with zero trust assumptions.
5. `tritonNextPowerOf2_eq_nextPowerOfTwo_instance`: confirms `tritonNextPowerOf2` agrees with the
   front end's `if n = 0 then 0 else Nat.nextPowerOfTwo n` for every `n : Nat` (plus concrete
   spot-checks at `0, 1, 2, 3, 4, 5, 6`), with zero trust assumptions. -/

namespace VeriTile.Tests.D6SwizzleHostBound

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle

/-- Host launch bound and Part 1 + Part 2 discharge of `SwizzlePerm`, `ntiles`, and `RoutingTables`
on both intra-node `demoCfg` (`hostNtilesNextPow2 = 4`) and multi-node `multiNodeCfg`
(`hostNtilesNextPow2 = 8`), with zero `hpow2` premise and zero trust assumptions. -/
theorem swizzle_host_bound_and_routingTables_instance :
    hostNtilesNextPow2 demoCfg = 4 ∧
    hostNtilesNextPow2 swizTwoCfg = 8 ∧
    hostNtilesNextPow2 multiNodeCfg = 8 ∧
    demoHostSwizRes.2.ntiles = 3 ∧
    demoHostSwizRes.2.tiledM 0 = 1 ∧ demoHostSwizRes.2.tiledM 1 = 0 ∧
    demoHostSwizRes.2.tiledM 2 = 2 ∧
    RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
      demoHostSwizRes.2.tiledM demoHostSwizRes.1 demoHostSwizRes.2.expertIds demoTopkIds ∧
    (let schedP1 := List.finRange multiNodeCfg.M
     let schedP2 := List.finRange (ntilesFrom multiNodeCfg
       (runCalcSortedGatherIndex multiNodeCfg multiNodeTopkIds demoStale schedP1 schedP1).1)
     let res := runRoutingAndSwizzle multiNodeCfg multiNodeTopkIds demoStale demoSwizStale 3 2
       (hostNtilesNextPow2 multiNodeCfg) schedP1 schedP1 schedP2
     res.2.ntiles = 4 ∧
     SwizzlePerm 4 (preExpertOfTile multiNodeCfg multiNodeTopkIds) res.2.tiledM res.2.expertIds ∧
     RoutingTables multiNodeCfg.M multiNodeCfg.tileSizeM 4 multiNodeCfg.numBlockM
       res.2.tiledM res.1 res.2.expertIds multiNodeTopkIds) := by
  obtain ⟨hnt, hrt⟩ :=
    routing_swizzle_host_discharges_routingTables demoCfg demoTopkIds demoStale demoSwizStale 1 2
      demoSchedA demoSchedA demoSwizSched demoTopkIds_valid (by decide) (by decide) (by decide)
      demoSchedA_isAtomic demoSchedA_isAtomic demoSwizSched_isAtomic
  have hnt3 : demoHostSwizRes.2.ntiles = 3 := hnt.trans demo_ntilesPad_eq
  rw [show (runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2
    (hostNtilesNextPow2 demoCfg) demoSchedA demoSchedA demoSwizSched) = demoHostSwizRes from rfl] at hrt
  rw [hnt3] at hrt
  have hvals : demoHostSwizRes.2.tiledM 0 = 1 ∧ demoHostSwizRes.2.tiledM 1 = 0 ∧
      demoHostSwizRes.2.tiledM 2 = 2 := by
    rw [demoHostSwizRes_eq_demoSwizRes]
    exact ⟨demoSwizRes_vals.2.1, demoSwizRes_vals.2.2.1, demoSwizRes_vals.2.2.2.1⟩
  exact ⟨demo_hostNtilesNextPow2_eq, swizTwo_hostNtilesNextPow2_eq, multiNode_hostNtilesNextPow2_eq,
    hnt3, hvals.1, hvals.2.1, hvals.2.2, hrt, swizzle_host_multinode_discharge⟩

/-- Concrete Part 1 + Part 2 witness through BOTH signed `consumerLaunch` (exact FP16 readback
`[2, 3, 4, 10]`) AND post-#1432 `barrierLaunch` with **zero `hpow2` premise** and ONLY A20
`d6_fixed_allgather_gathered`. -/
theorem swizzle_host_demo_consumer_and_barrier_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let st := swizBlockState 3 (fun o => (o : ℝ) + 2) (fun o => if o = 0 then 1 else 2)
      demoHostSwizRes.1 demoHostSwizRes.2
    let lC := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 2 1 demoShape.bk 1
      demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0 (3 * ((1 + 1 - 1) / 1)) symm reach w
    let lB := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 2 1 demoShape.bk 1 demoShape.topk demoShape.M 1 demoShape.K 1 1 1 1 1 1 1 0
      (3 * ((1 + 1 - 1) / 1)) symm reach w
    SoundLaunch lC ∧ DRF lC (DistState.single st) ∧ Completes lC (DistState.single st) ∧
    (∀ s f, Run lC (lC.initial (DistState.single st)) s f → Complete f →
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 2⟩ = MemCell.of .fp16 (some 4) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 3⟩ = MemCell.of .fp16 (some 10)) ∧
    SoundLaunch lB ∧ DRF lB (DistState.single st) ∧
    (∀ sched f, Run lB (lB.initial (DistState.single st)) sched f → ¬ Fault lB f) ∧
    CanCompleteFromEveryPrefix lB (DistState.single st) ∧
    Completes lB (DistState.single st) := by
  obtain ⟨-, -, -, hSC, hDC, hCC, hOutC⟩ := demo_host_swizzle_consumer_launch_values symm reach w gsrc
  obtain ⟨hSB, hDB, hNFB, hCanB, hCB⟩ := demo_host_swizzle_barrier_launch_values symm reach w gsrc
  exact ⟨hSC, hDC, hCC, hOutC, hSB, hDB, hNFB, hCanB, hCB⟩

/-- Two distinct swizzle `atomic_add` schedules on `swizTwoCfg` under `hostNtilesNextPow2 = 8`
produce distinct `[1, 2, 0, 3]` vs `[2, 1, 0, 3]` that both yield DRF, completion, and identical
FP16 outputs (`c[0] = 2`, `c[5] = 14`, all 6 cells equal), with zero `hpow2` premise and ONLY A20
`d6_fixed_allgather_gathered`. -/
theorem swizzle_host_two_atomic_orders_instance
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
        ∀ t : Fin 6, fA.mem.cell ⟨.global 0, ⟨"c"⟩, t.val⟩ = fB.mem.cell ⟨.global 0, ⟨"c"⟩, t.val⟩) :=
  swizzle_host_two_atomic_orders_distinct_tiledM_same_output symm reach w gsrc

/-- Dropping `+ num_experts` from `hostNtilesPadApprox` on `demoCfg` yields `2 < 3 = ntilesPad`
and refutes both `SwizzlePerm` and `RoutingTables`, with zero trust assumptions. -/
theorem swizzle_host_dropped_num_experts_negative_instance :
    let dropped := tritonNextPowerOf2 (Routing.cdiv (demoCfg.ntokens * demoCfg.topk) demoCfg.tileSizeM)
    let resBad := runRoutingAndSwizzle demoCfg demoTopkIds demoStale demoSwizStale 1 2 dropped
      demoSchedA demoSchedA demoSwizSched
    dropped = 2 ∧
    ¬ (ntilesPad demoCfg demoTopkIds ≤ dropped) ∧
    ¬ SwizzlePerm 3 (preExpertOfTile demoCfg demoTopkIds) resBad.2.tiledM resBad.2.expertIds ∧
    ¬ RoutingTables demoCfg.M demoCfg.tileSizeM 3 demoCfg.numBlockM
        resBad.2.tiledM resBad.1 resBad.2.expertIds demoTopkIds :=
  dropped_num_experts_violates_hpow2_and_fails

/-- `tritonNextPowerOf2` agrees with the front end's `if n = 0 then 0 else Nat.nextPowerOfTwo n`
for every `n : Nat` (`tritonNextPowerOf2_eq_nextPowerOfTwo`), with concrete spot-checks at
`0, 1, 2, 3, 4, 5, 6` and zero trust assumptions. -/
theorem tritonNextPowerOf2_eq_nextPowerOfTwo_instance :
    (∀ n : Nat, tritonNextPowerOf2 n = if n = 0 then 0 else Nat.nextPowerOfTwo n) ∧
    tritonNextPowerOf2 0 = 0 ∧
    Nat.nextPowerOfTwo 1 = 1 ∧
    Nat.nextPowerOfTwo 2 = 2 ∧
    Nat.nextPowerOfTwo 3 = 4 ∧
    Nat.nextPowerOfTwo 4 = 4 ∧
    Nat.nextPowerOfTwo 5 = 8 ∧
    Nat.nextPowerOfTwo 6 = 8 := by
  refine ⟨tritonNextPowerOf2_eq_nextPowerOfTwo, rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa using (tritonNextPowerOf2_eq_nextPowerOfTwo 1).symm.trans
      (tritonNextPowerOf2_eq_pow (k := 0) (by decide) (by decide) (Or.inl rfl))
  · simpa using (tritonNextPowerOf2_eq_nextPowerOfTwo 2).symm.trans
      (tritonNextPowerOf2_eq_pow (k := 1) (by decide) (by decide) (Or.inr (by decide)))
  · simpa using (tritonNextPowerOf2_eq_nextPowerOfTwo 3).symm.trans
      (tritonNextPowerOf2_eq_pow (k := 2) (by decide) (by decide) (Or.inr (by decide)))
  · simpa using (tritonNextPowerOf2_eq_nextPowerOfTwo 4).symm.trans
      (tritonNextPowerOf2_eq_pow (k := 2) (by decide) (by decide) (Or.inr (by decide)))
  · simpa using (tritonNextPowerOf2_eq_nextPowerOfTwo 5).symm.trans
      (tritonNextPowerOf2_eq_pow (k := 3) (by decide) (by decide) (Or.inr (by decide)))
  · simpa using (tritonNextPowerOf2_eq_nextPowerOfTwo 6).symm.trans
      (tritonNextPowerOf2_eq_pow (k := 3) (by decide) (by decide) (Or.inr (by decide)))

#axiomsClean swizzle_host_bound_and_routingTables_instance
#axiomsClean swizzle_host_demo_consumer_and_barrier_instance
#axiomsClean swizzle_host_two_atomic_orders_instance
#axiomsClean swizzle_host_dropped_num_experts_negative_instance
#axiomsClean tritonNextPowerOf2_eq_nextPowerOfTwo_instance

/--
info: Trust assumptions used by swizzle_host_bound_and_routingTables_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions swizzle_host_bound_and_routingTables_instance

/--
info: Trust assumptions used by swizzle_host_demo_consumer_and_barrier_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions swizzle_host_demo_consumer_and_barrier_instance

/--
info: Trust assumptions used by swizzle_host_two_atomic_orders_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions swizzle_host_two_atomic_orders_instance

/--
info: Trust assumptions used by swizzle_host_dropped_num_experts_negative_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions swizzle_host_dropped_num_experts_negative_instance

/--
info: Trust assumptions used by tritonNextPowerOf2_eq_nextPowerOfTwo_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonNextPowerOf2_eq_nextPowerOfTwo_instance

end VeriTile.Tests.D6SwizzleHostBound
