import bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamWitness
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D6 routing-to-consumer stream-ordered memory handoff (`#1945`)

Uses only public exports (zero `open private`) of
`bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamWitness` (and transitively
`RoutingStreamLaunch` and `RoutingStreamHandoff`). Closed client checks covering:

1. `routing_stream_launch_sound_instance`: `SoundLaunch` of `routingConsumerLaunch` on `demoCfg`
   with zero trust assumptions.
2. `routing_stream_handoff_launch_instance`: generic headline theorem
   `routing_stream_handoff_launch` (discharging all four `hsorted_mem`, `htiled_mem`,
   `hexperts_mem`, `hntp_mem` premises directly from one stream-ordered `Launch` across all 8 CTA
   `__syncthreads()` `RoundEdge` barriers and both B3(b) stream handoffs), carrying **only** A20
   (`d6_fixed_allgather_gathered`) and B3(b) (`same_rank_current_stream_order`).
3. `routing_stream_discharges_consumer_launch_instance`: headline bridge
   `routing_stream_handoff_discharges_consumer_launch` showing every post-K2 pre-consumer cut
   discharges all four `h*_mem` premises and directly fires both
   `SwizzleKernel.routing_swizzle_to_consumer_launch` and
   `SwizzleKernel.routing_swizzle_to_consumer_barrier_launch`, carrying **only** A20 and B3(b).
4. `demo_routing_stream_handoff_instance`: non-vacuous concrete end-to-end run on `demoCfg`
   starting from stale routing buffers (`sorted = 99`, `experts/tiled/segS/segE = 77`,
   `ntiles = 0`, `c = 999`), yielding non-identity `tiled_m = [1, 0, 2]`, `ntiles = 3`, and exact
   nonzero FP16 output readback `c = [2, 3, 4, 10]`, carrying **only** A20 and B3(b).
5. `routing_stream_negatives_instance`: both load-bearing must-fail negative theorems
   (`dropped_k1_phase_barrier_not_drf` dropping K1 CTA phase barrier #4, and
   `dropped_stream_order_not_drf` dropping consumer CTA 0's B3(b) stream wait), each proving
   `¬ DRF` via an explicit `DataRace` plus corrupted routing/FP16 handoff, with zero trust
   assumptions. -/

namespace VeriTile.Tests.D6RoutingStreamHandoff

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Dist.CurrentStreamOrder
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle
open VeriTile.Bench.MoeAGGroupGemm.StreamHandoff

/-- `SoundLaunch` of the unified routing-to-consumer stream-ordered launch on `demoCfg`
(zero trust assumptions). -/
theorem routing_stream_launch_sound_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w) :=
  routingConsumerLaunch_sound demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w

/-- Generic headline theorem `routing_stream_handoff_launch` re-checked from a public client
(zero `h*_mem` premises; ONLY A20 `d6_fixed_allgather_gathered` and B3(b)
`same_rank_current_stream_order`). -/
theorem routing_stream_handoff_launch_instance
    (σ₀ : DistState) (rank : Rank) (pe : Nat)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize) (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule _ schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r
      (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 rank (cfg.numBlockM * ((N + BN - 1) / BN)) pe i))
    (order23 : ∀ p, p < cfg.numBlockM * ((N + BN - 1) / BN) →
      Assumption.same_rank_current_stream_order
        (use23 rank (cfg.numBlockM * ((N + BN - 1) / BN)) pe p)) :
    let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w
    SoundLaunch l ∧ DRF l σ₀ ∧
    (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ := by
  obtain ⟨hS, hD, hNF, _, hCan, hComp⟩ :=
    routing_stream_handoff_launch σ₀ rank pe cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz x r symm reach w
      hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hzero1 hzero2 host hgrid hgather
      gsrc order12 order23
  exact ⟨hS, hD, hNF, hCan, hComp⟩

/-- Post-K2 pre-consumer cut theorem `routing_stream_handoff_discharges_consumer_launch`
re-checked from a public client: discharges all four `h*_mem` premises and directly fires both
`SwizzleKernel.routing_swizzle_to_consumer_launch` and
`SwizzleKernel.routing_swizzle_to_consumer_barrier_launch`. -/
theorem routing_stream_discharges_consumer_launch_instance
    (σ₀ : DistState) (rank : Rank) (pe : Nat)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk) (B : StreamBuffers)
    (bar : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize) (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule _ schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r
      (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 rank (cfg.numBlockM * ((N + BN - 1) / BN)) pe i))
    (order23 : ∀ p, p < cfg.numBlockM * ((N + BN - 1) / BN) →
      Assumption.same_rank_current_stream_order
        (use23 rank (cfg.numBlockM * ((N + BN - 1) / BN)) pe p)) :
    let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w
    let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
    DRF l σ₀ ∧
    ∃ sched f, Run l (l.initial σ₀) sched f ∧
      (∀ i : Fin 2, f.pc (k1Thread rank gridSize i) = none) ∧
      (∀ i : Fin 2, f.pc (k2Thread rank gridSize i) = none) ∧
      (∀ p < gridSize, f.pc (gridAgent rank p) = some (.ready .consStreamWait)) := by
  obtain ⟨hD, hEx, _⟩ :=
    routing_stream_handoff_discharges_consumer_launch σ₀ rank pe cfg K bk posBk B bar
      BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwiz x r symm reach w
      hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hzero1 hzero2 host hgrid hgather
      gsrc order12 order23
  exact ⟨hD, hEx⟩

/-- Non-vacuous concrete stream-ordered witness on `demoCfg` from stale routing buffers to exact
nonzero FP16 consumer output `[2, 3, 4, 10]` (ONLY A20 and B3(b)). -/
theorem demo_routing_stream_handoff_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 0 (demoCfg.numBlockM * ((1 + 1 - 1) / 1)) 0 i))
    (order23 : ∀ p, p < demoCfg.numBlockM * ((1 + 1 - 1) / 1) →
      Assumption.same_rank_current_stream_order
        (use23 0 (demoCfg.numBlockM * ((1 + 1 - 1) / 1)) 0 p)) :
    let l := routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    SoundLaunch l ∧ DRF l demoStreamInitState ∧
    (∀ sched f, Run l (l.initial demoStreamInitState) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l demoStreamInitState ∧ Completes l demoStreamInitState ∧
    (∀ sched f, Run l (l.initial demoStreamInitState) sched f → Complete f →
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.tiled 0 = 1 ∧
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.tiled 1 = 0 ∧
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.tiled 2 = 2 ∧
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.ntiles 0 = 3 ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 2) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 1⟩ = MemCell.of .fp16 (some 3) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 2⟩ = MemCell.of .fp16 (some 4) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 3⟩ = MemCell.of .fp16 (some 10)) :=
  demo_routing_stream_handoff symm reach w gsrc order12 order23

/-- Both load-bearing must-fail negative controls: dropping K1 CTA phase barrier #4 OR dropping
consumer CTA 0's B3(b) stream wait causes `¬ DRF` (`DataRace`) and corrupted handoff/output
(zero trust assumptions). -/
theorem routing_stream_negatives_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let lNoBar := routingConsumerLaunchNoK1Bar4 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    let lNoStream := routingConsumerLaunchNoStream2 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    (¬ DRF lNoBar demoStreamInitState ∧
      ∃ sched f, Run lNoBar (lNoBar.initial demoStreamInitState) sched f ∧
        DataRace lNoBar f.history ∧
        readCellInt f.mem 0 demoStreamBuffers.sorted 0 = padSentinel ∧
        readCellInt f.mem 0 demoStreamBuffers.sorted 0 ≠ demoSwizRes.1 0) ∧
    (¬ DRF lNoStream demoStreamInitState ∧
      ∃ sched f, Run lNoStream (lNoStream.initial demoStreamInitState) sched f ∧
        DataRace lNoStream f.history ∧
        f.pc (gridAgent 0 0) = none ∧
        f.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 999) ∧
        f.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ ≠ MemCell.of .fp16 (some 2)) :=
  ⟨dropped_k1_phase_barrier_not_drf symm reach w,
   dropped_stream_order_not_drf symm reach w⟩

#axiomsClean routing_stream_launch_sound_instance
#axiomsClean routing_stream_handoff_launch_instance
#axiomsClean routing_stream_discharges_consumer_launch_instance
#axiomsClean demo_routing_stream_handoff_instance
#axiomsClean routing_stream_negatives_instance

/--
info: Trust assumptions used by routing_stream_launch_sound_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions routing_stream_launch_sound_instance

/--
info: Trust assumptions used by routing_stream_handoff_launch_instance:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_stream_handoff_launch_instance

/--
info: Trust assumptions used by routing_stream_discharges_consumer_launch_instance:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_stream_discharges_consumer_launch_instance

/--
info: Trust assumptions used by demo_routing_stream_handoff_instance:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_routing_stream_handoff_instance

/--
info: Trust assumptions used by routing_stream_negatives_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions routing_stream_negatives_instance

end VeriTile.Tests.D6RoutingStreamHandoff
