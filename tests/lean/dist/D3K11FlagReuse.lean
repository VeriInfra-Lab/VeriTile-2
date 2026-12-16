import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.K11FlagReuse
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
Public client for VeriTile-2 issue #185 (NEW-3 — D3 K11 flag-reuse invariant across consecutive
launches, owner decision `bq` q3 (a)). Zero `open private`.

Exercises every public theorem of
`bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.K11FlagReuse`:
1. **Front-end lowering of a hand-quoted D3 K11 call (`d3_k11_i64_source_correspondence_client`)**:
   4-PE (`2 × 2`) exact `SourceGroup` emission sequence for a hand-quoted copy of
   `barrier_all_intra_node_atomic_cas_block(local_rank, rank, local_world_size, signal_pad + 1 + nnodes)`
   with `signalRegion = .int64` (not D3's compiled call; none exists until the front end accepts the
   full D3 entry (#1476), and no theorem relates the per-lane emissions to the model's CTA-level groups).
2. **Concrete 2-launch 4-PE (`2 × 2` multi-node) reuse from a dirty initial `signal_pad`
   (`d3_two_launch_4pe_dirty_init_client`)**:
   `SoundLaunch`, `DRF` (zero `CountingEdge`s), `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
   `ImplementsAll`, concrete distinct launch-0 and launch-1 payload readbacks on both node 0 and
   node 1, `FlagsZero` restoration, exterior sentinel preservation, K11 flag-zero precondition
   discharge at every K11 entry, and intra-node K11 `HB` in both launches.
3. **Arbitrary `K`-launch & inductive reuse (`d3_arbitrary_k_inductive_reuse_client`)**:
   parametric `K`-launch correctness + inductive feeding of any completed `K`-launch final state
   into `M` subsequent launches (`d3Reuse_inductive_step`).
4. **Side-by-side positive contrast + all three concrete negative controls on `geom1x2`** (variants of the same model; see Section 8 of the module for what Neg 1 and Neg 3 say about the source):
   - Positive contrast from the exact same `dirtyInit1x2 putCellWrites` (`Safe`, `DRF`, `FlagsZero`,
     reads `103`).
   - Neg 1 (`negNoZero_defects`): omit L139 zeroing → `DataRace` (`¬ DRF`), stale read `999 ≠ 103`,
     leftover dirty flag `1` (`¬ FlagsZero`).
   - Neg 2 (`negNoOpenBar_defects`): omit L142 opening PE barrier → `DataRace` (`¬ DRF`) on
     `flagCell r1 lp0` and permanent lost-signal deadlock (`¬ CanCompleteFromEveryPrefix`).
   - Neg 3 (`negNoCloseBar_defects`): omit L310 closing PE barrier between Launch 0 and Launch 1
     (while keeping both L139 and L142 in both launches) → `DataRace` (`¬ DRF`) on `padSignalCell r1`.
-/

namespace VeriTile.Tests.D3K11FlagReuse

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ## 1. Front-end lowering of a hand-quoted copy of the D3 L272 call (4 PEs, `2 × 2`) -/

theorem d3_k11_i64_source_correspondence_client :
    let r2 : Fin geom2x2.W := ⟨2, by decide⟩
    let r3 : Fin geom2x2.W := ⟨3, by decide⟩
    let b2 := d3K11Body (geom2x2.localRankOf r2).val r2.val geom2x2.localWorldSize geom2x2.nnodes "signal_pad"
    let b3 := d3K11Body (geom2x2.localRankOf r3).val r3.val geom2x2.localWorldSize geom2x2.nnodes "signal_pad"
    sourceCuts (d3SourceArgs r2 1) b2.start default 4 =
      some ([srcSendGroup r2 ⟨1, by decide⟩, srcRecvGroup r2 ⟨1, by decide⟩] ++ srcPhase128 r2 1) ∧
    sourceCuts (d3SourceArgs r3 0) b3.start default 4 =
      some ([srcSendGroup r3 ⟨0, by decide⟩, srcRecvGroup r3 ⟨0, by decide⟩] ++ srcPhase128 r3 0) ∧
    sourceCuts (d3SourceArgs r3 127) b3.start default 2 =
      some (srcPhase128 r3 127) ∧
    (b2.start.prepare { d3SourceArgs r2 1 with signalRegion := fun _ => none } default).isNone =
      Bool.true :=
  d3K11_source_cuts_4pe

/-! ## 2. Concrete 2-Launch 4-PE (`2 × 2` Multi-Node) Reuse from Dirty `signal_pad` -/

private def r0_2x2 : Fin geom2x2.W := ⟨0, by decide⟩
private def r1_2x2 : Fin geom2x2.W := ⟨1, by decide⟩
private def r2_2x2 : Fin geom2x2.W := ⟨2, by decide⟩
private def r3_2x2 : Fin geom2x2.W := ⟨3, by decide⟩
private def lp0_2x2 : Fin geom2x2.localWorldSize := ⟨0, by decide⟩
private def lp1_2x2 : Fin geom2x2.localWorldSize := ⟨1, by decide⟩

/-- Dirty 4-PE initial state: every K11 flag word starts dirty (`= 99`), payloads start stale
(`= 555`), and an exterior sentinel cell `("sentinel", 0)` on rank 2 starts at `777`. -/
private noncomputable def dirtyInit4pe : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      | .global _, { name := "signal_pad" }, _ => .of .nat 99
      | .global _, { name := "payload" }, _ => .of .nat 555
      | .global 2, { name := "sentinel" }, 0 => .of .nat 777
      | _, _, _ => .of .nat 0 }

/-- Concrete 2-launch 4-PE (`2 × 2`) client from `dirtyInit4pe` with `putCellWrites`:
verifies `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`,
K11 zero-flag precondition discharge on every reachable state, distinct launch-0 and launch-1
readbacks on both nodes, final `FlagsZero`, exterior sentinel preservation (`= 777`), and
intra-node K11 `HB` in both launch 0 and launch 1 across both nodes. -/
theorem d3_two_launch_4pe_dirty_init_client :
    let l := d3ReuseLaunch geom2x2 2 putCellWrites
    SoundLaunch l ∧
    DRF l dirtyInit4pe ∧
    Safe l dirtyInit4pe ∧
    CanCompleteFromEveryPrefix l dirtyInit4pe ∧
    Completes l dirtyInit4pe ∧
    ImplementsAll l dirtyInit4pe (D3ReusePost geom2x2 2 dirtyInit4pe) ∧
    (∀ sched f, Run l (l.initial dirtyInit4pe) sched f →
      ∀ (s : Fin geom2x2.W) (k : Nat), k < 2 → ∀ (t : Fin geom2x2.localWorldSize),
        f.pc (ctaAgent s) = some (.waiting (sendCasHead geom2x2 s t) (sendCasTail geom2x2 s t)
          (fun _ => k * geom2x2.launchStride + (2 + t.val) + 1)) →
        (f.mem.cell (geom2x2.flagCell (geom2x2.peerOf s t) (geom2x2.localRankOf s))).readAs .nat = some 0) ∧
    ∃ sched final,
      Run l (l.initial dirtyInit4pe) sched final ∧
      Complete final ∧
      ¬ DataRace l final.history ∧
      FlagsZero geom2x2 final.mem ∧
      -- Node 0: rank 1 observes rank 0's distinct launch-0 and launch-1 payloads
      final.mem.cell (geom2x2.obsCell r1_2x2 lp0_2x2 0) = .of .nat (geom2x2.payloadVal r0_2x2 0) ∧
      final.mem.cell (geom2x2.obsCell r1_2x2 lp0_2x2 1) = .of .nat (geom2x2.payloadVal r0_2x2 1) ∧
      geom2x2.payloadVal r0_2x2 0 ≠ geom2x2.payloadVal r0_2x2 1 ∧
      -- Node 1: rank 2 observes rank 3's distinct launch-0 and launch-1 payloads
      final.mem.cell (geom2x2.obsCell r2_2x2 lp1_2x2 0) = .of .nat (geom2x2.payloadVal r3_2x2 0) ∧
      final.mem.cell (geom2x2.obsCell r2_2x2 lp1_2x2 1) = .of .nat (geom2x2.payloadVal r3_2x2 1) ∧
      geom2x2.payloadVal r3_2x2 0 ≠ geom2x2.payloadVal r3_2x2 1 ∧
      -- Exterior sentinel preserved byte-for-byte
      final.mem.cell ⟨.global 2, "sentinel", 0⟩ = .of .nat 777 ∧
      -- Intra-node K11 HB in BOTH launch 0 and launch 1 (node 0: r0 → r1; node 1: r3 → r2)
      (∀ (k : Nat), k < 2 →
        (∃ iPre iSend iRecv iPost, iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
          HB l final.history (payloadCell r0_2x2) iPre iPost) ∧
        (∃ iPre iSend iRecv iPost, iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
          HB l final.history (payloadCell r3_2x2) iPre iPost)) := by
  obtain ⟨hSound, hDrf, hSafe, hEvery, hComp, hImpl⟩ :=
    d3ReuseLaunch_correct geom2x2 2 putCellWrites dirtyInit4pe
  have ⟨sched, final, hrun, hdone, hnoRace⟩ := hComp
  obtain ⟨hFz, hObs, hExt⟩ := hImpl.2 sched final hrun hdone
  refine ⟨hSound, hDrf, hSafe, hEvery, hComp, hImpl,
    fun cs f hr s k hk t hat => d3ReuseLaunch_flags_zero_at_k11_entry geom2x2 2 putCellWrites dirtyInit4pe hr s k hk t hat,
    sched, final, hrun, hdone, hnoRace, hFz (by decide), ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have hpeer : geom2x2.peerOf r1_2x2 lp0_2x2 = r0_2x2 := by decide
    simpa [hpeer] using hObs r1_2x2 lp0_2x2 0 (by decide)
  · have hpeer : geom2x2.peerOf r1_2x2 lp0_2x2 = r0_2x2 := by decide
    simpa [hpeer] using hObs r1_2x2 lp0_2x2 1 (by decide)
  · decide
  · have hpeer : geom2x2.peerOf r2_2x2 lp1_2x2 = r3_2x2 := by decide
    simpa [hpeer] using hObs r2_2x2 lp1_2x2 0 (by decide)
  · have hpeer : geom2x2.peerOf r2_2x2 lp1_2x2 = r3_2x2 := by decide
    simpa [hpeer] using hObs r2_2x2 lp1_2x2 1 (by decide)
  · decide
  · have hsent := hExt ⟨.global 2, "sentinel", 0⟩
      (fun _ h => by simp at h)
      (fun _ h => by simp [payloadCell] at h)
      (fun _ _ _ _ h => by simp [D3Geom.obsCell] at h)
    simpa [dirtyInit4pe] using hsent
  · intro k hk
    obtain ⟨i1, i2, i3, i4, h12, h23, h34, _, _, _, _, _, _, _, hhb01⟩ :=
      d3ReuseLaunch_k11_hb_every_launch geom2x2 2 putCellWrites dirtyInit4pe hrun hdone k hk r0_2x2 r1_2x2 (by decide) (payloadCell r0_2x2)
    obtain ⟨j1, j2, j3, j4, g12, g23, g34, _, _, _, _, _, _, _, hhb32⟩ :=
      d3ReuseLaunch_k11_hb_every_launch geom2x2 2 putCellWrites dirtyInit4pe hrun hdone k hk r3_2x2 r2_2x2 (by decide) (payloadCell r3_2x2)
    exact ⟨⟨i1, i2, i3, i4, h12, h23, h34, hhb01⟩, ⟨j1, j2, j3, j4, g12, g23, g34, hhb32⟩⟩

/-! ## 3. Arbitrary `K`-Launch & Inductive Reuse Composition Client -/

/-- Parametric `K`-launch client for arbitrary multi-node geometry `g`, arbitrary `K > 0`,
subsequent `M` launches, and arbitrary (even dirty) initial state `σ`. -/
theorem d3_arbitrary_k_inductive_reuse_client (g : D3Geom) (K M : Nat) (hK : 0 < K) (σ : DistState) :
    let lK := d3ReuseLaunch g K putCellWrites
    let lM := d3ReuseLaunch g M putCellWrites
    SoundLaunch lK ∧
    DRF lK σ ∧
    Safe lK σ ∧
    CanCompleteFromEveryPrefix lK σ ∧
    Completes lK σ ∧
    ImplementsAll lK σ (D3ReusePost g K σ) ∧
    (∀ sched f, Run lK (lK.initial σ) sched f → Complete f →
      FlagsZero g f.mem ∧
      ImplementsAll lM f.mem (D3ReusePost g M f.mem) ∧
      CanCompleteFromEveryPrefix lM f.mem ∧
      Completes lM f.mem ∧
      (∀ (k : Nat), k < K → ∀ (r₁ r₂ : Fin g.W), g.nodeOf r₁ = g.nodeOf r₂ → ∀ p,
        ∃ iPre iSend iRecv iPost, iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
          HB lK f.history p iPre iPost)) := by
  obtain ⟨hSound, hDrf, hSafe, hEvery, hComp, hImpl⟩ :=
    d3ReuseLaunch_correct g K putCellWrites σ
  refine ⟨hSound, hDrf, hSafe, hEvery, hComp, hImpl, fun sched f hrun hdone => ?_⟩
  obtain ⟨hFz, hImplM, hEveryM, hCompM⟩ := d3Reuse_inductive_step g K M hK putCellWrites σ hrun hdone
  refine ⟨hFz, hImplM, hEveryM, hCompM, fun k hk r₁ r₂ hsame p => ?_⟩
  obtain ⟨i1, i2, i3, i4, h12, h23, h34, _, _, _, _, _, _, _, hhb⟩ :=
    d3ReuseLaunch_k11_hb_every_launch g K putCellWrites σ hrun hdone k hk r₁ r₂ hsame p
  exact ⟨i1, i2, i3, i4, h12, h23, h34, hhb⟩

/-! ## 4. Positive Contrast + All Three Concrete Negative Controls on `geom1x2` -/

/-- Positive contrast from the EXACT SAME dirty initial state `dirtyInit1x2 putCellWrites` on
which Neg 1 fails: unmodified `d3ReuseLaunch geom1x2 1 putCellWrites` IS `Safe`, `DRF`,
`CanCompleteFromEveryPrefix`, `Completes`, restores `FlagsZero`, and reads exact `103`
(`geom1x2.payloadVal r0_1x2 0`), NOT stale `999`. -/
theorem d3_positive_from_dirty_1x2_client :
    let l := d3ReuseLaunch geom1x2 1 putCellWrites
    let σ₀ := dirtyInit1x2 putCellWrites
    SoundLaunch l ∧
    DRF l σ₀ ∧
    Safe l σ₀ ∧
    CanCompleteFromEveryPrefix l σ₀ ∧
    Completes l σ₀ ∧
    ∃ sched final,
      Run l (l.initial σ₀) sched final ∧
      Complete final ∧
      ¬ DataRace l final.history ∧
      FlagsZero geom1x2 final.mem ∧
      final.mem.cell (geom1x2.obsCell r1_1x2 lp0_1x2 0) = .of .nat 103 := by
  obtain ⟨hSound, hDrf, hSafe, hEvery, hComp, hImpl⟩ :=
    d3ReuseLaunch_correct geom1x2 1 putCellWrites (dirtyInit1x2 putCellWrites)
  have ⟨sched, final, hrun, hdone, hnoRace⟩ := hComp
  obtain ⟨hFz, hObs, _⟩ := hImpl.2 sched final hrun hdone
  refine ⟨hSound, hDrf, hSafe, hEvery, hComp, sched, final, hrun, hdone, hnoRace, hFz (by decide), ?_⟩
  have hpeer : geom1x2.peerOf r1_1x2 lp0_1x2 = r0_1x2 := by decide
  have hval : geom1x2.payloadVal r0_1x2 0 = 103 := by decide
  simpa [hpeer, hval] using hObs r1_1x2 lp0_1x2 0 (by decide)

/-- Negative Control 1 client: omitting L139 zeroing before L142 from `dirtyInit1x2 putCellWrites`
causes premature K11 release, a concrete `DataRace` (`¬ DRF`) on `payloadCell r0`, stale readback
`999 ≠ 103`, and leftover dirty flag `1` (`¬ FlagsZero`). -/
theorem d3_neg1_omit_l137_zero_client :
    (∃ sched final,
      Run (negNoZeroLaunch geom1x2 1 putCellWrites)
        ((negNoZeroLaunch geom1x2 1 putCellWrites).initial (dirtyInit1x2 putCellWrites)) sched final ∧
      Complete final ∧
      DataRace (negNoZeroLaunch geom1x2 1 putCellWrites) final.history ∧
      final.mem.cell (geom1x2.obsCell r1_1x2 lp0_1x2 0) = .of .nat 999 ∧
      final.mem.cell (geom1x2.obsCell r1_1x2 lp0_1x2 0) ≠ .of .nat (geom1x2.payloadVal r0_1x2 0) ∧
      final.mem.cell (geom1x2.flagCell r1_1x2 lp0_1x2) = .of .nat 1 ∧
      ¬ FlagsZero geom1x2 final.mem) ∧
    ¬ DRF (negNoZeroLaunch geom1x2 1 putCellWrites) (dirtyInit1x2 putCellWrites) :=
  negNoZero_defects putCellWrites

/-- Negative Control 2 client: omitting L142 opening PE barrier between L139 zeroing and L272 K11
from clean `cleanInit1x2 putCellWrites` causes BOTH a concrete `DataRace` (`¬ DRF`) on
`flagCell r1 lp0` AND permanent lost-signal deadlock (`¬ CanCompleteFromEveryPrefix`). -/
theorem d3_neg2_omit_l142_open_barrier_client :
    (∃ sched mid,
      Run (negNoOpenBarLaunch putCellWrites)
        ((negNoOpenBarLaunch putCellWrites).initial (cleanInit1x2 putCellWrites)) sched mid ∧
      DataRace (negNoOpenBarLaunch putCellWrites) mid.history ∧
      ¬ ∃ rest final, Run (negNoOpenBarLaunch putCellWrites) mid rest final ∧ Complete final) ∧
    ¬ DRF (negNoOpenBarLaunch putCellWrites) (cleanInit1x2 putCellWrites) ∧
    ¬ CanCompleteFromEveryPrefix (negNoOpenBarLaunch putCellWrites) (cleanInit1x2 putCellWrites) :=
  negNoOpenBar_defects putCellWrites

/-- Negative Control 3 client: omitting L310 closing PE barrier between Launch 0 and Launch 1
(while keeping both L139 and L142 in both launches) causes a concrete `DataRace` (`¬ DRF`) on
`padSignalCell r1` between Launch 0's `readPeersSeg` and Launch 1's opening L139 `zeroFlagsSeg`. -/
theorem d3_neg3_omit_l311_close_barrier_client :
    (∃ sched mid,
      Run (negNoCloseBarLaunch putCellWrites)
        ((negNoCloseBarLaunch putCellWrites).initial (cleanInit1x2 putCellWrites)) sched mid ∧
      DataRace (negNoCloseBarLaunch putCellWrites) mid.history) ∧
    ¬ DRF (negNoCloseBarLaunch putCellWrites) (cleanInit1x2 putCellWrites) :=
  negNoCloseBar_defects putCellWrites

/-! ## 5. Axiom & Trust-Assumption Audits -/

#axiomsClean d3_k11_i64_source_correspondence_client
#axiomsClean d3_two_launch_4pe_dirty_init_client
#axiomsClean d3_arbitrary_k_inductive_reuse_client
#axiomsClean d3_positive_from_dirty_1x2_client
#axiomsClean d3_neg1_omit_l137_zero_client
#axiomsClean d3_neg2_omit_l142_open_barrier_client
#axiomsClean d3_neg3_omit_l311_close_barrier_client

#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3K11_source_cuts_4pe
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3ReuseLaunch_sound
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3ReuseLaunch_drf
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3ReuseLaunch_safe
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3ReuseLaunch_canCompleteFromEveryPrefix
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3ReuseLaunch_completes
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3ReuseLaunch_flags_zero_at_k11_entry
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3ReuseLaunch_k11_hb_every_launch
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3ReuseLaunch_implementsAll
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3Reuse_inductive_step
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.d3ReuseLaunch_correct
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.negNoZero_defects
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.negNoOpenBar_defects
#axiomsClean VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse.negNoCloseBar_defects

#print_trust_assumptions d3_k11_i64_source_correspondence_client
#print_trust_assumptions d3_two_launch_4pe_dirty_init_client
#print_trust_assumptions d3_arbitrary_k_inductive_reuse_client
#print_trust_assumptions d3_positive_from_dirty_1x2_client
#print_trust_assumptions d3_neg1_omit_l137_zero_client
#print_trust_assumptions d3_neg2_omit_l142_open_barrier_client
#print_trust_assumptions d3_neg3_omit_l311_close_barrier_client

end VeriTile.Tests.D3K11FlagReuse
