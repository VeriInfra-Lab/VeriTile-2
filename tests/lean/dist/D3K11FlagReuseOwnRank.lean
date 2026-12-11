import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.K11FlagReuseOwnRank
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
Public client for VeriTile-2 issue #185 (NEW-3 — D3 P7 K11 flag reuse at `reach = .ownRank`,
owner decision 9.8). Zero `open private`.

Exercises every public theorem of
`bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.K11FlagReuseOwnRank` strictly at
`ShmemReach.ownRank`:
1. **Front-end `.atomic .sys .relaxed` flag-zeroing lowering (`d3_sysZero_source_lowering_client`)**:
   hand-quoted `st(signal_pad + 3 + t, 0, scope="sys", semantic="relaxed")` on `geom2x2`
   (not tied by `check_sources.py` to the pinned D3 file, whose full entry the front end refuses, first at L155).
2. **Option 1 (`sysZeroLaunch .ownRank geom2x2 2 putCellWrites`) from dirty initial flags (`= 7`,
   exterior sentinel `= 97`)**:
   full judgment bundle (`SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
   `ImplementsAll`, `k11_hb_every_launch`, `inductive_reuse`), concrete numeric `obsCell` readbacks
   across launches 0 and 1 (`105`, `209`, `106`, `210`, `107`, `211`, `108`, `212`), final
   `FlagsZero`, exterior sentinel `= 97` preservation, and K11 zero-flag entry precondition.
3. **Option 2 (`noZeroLaunch .ownRank geom2x2 2 putCellWrites`) from clean initial flags (`= 0`,
   exterior sentinel `= 97`)**:
   full judgment bundle, concrete numeric `obsCell` readbacks across launches 0 and 1, final
   `FlagsZero`, exterior sentinel `= 97` preservation, and inductive reuse.
4. **All three must-fail negative controls strictly at `ShmemReach.ownRank` + direct dirty-init contrast**:
   - Neg 1 (`d3_plainZero_ownRank_race_client`): `.plainZero` races on `flagCell r0 lp1`
     (`DataRace`, `¬ DRF`, `¬ Safe`, `¬ ImplementsAll`) on the exact same `dirtyInit4pe`.
   - Neg 2 (`d3_noZero_dirty_deadlock_client`): `.noZero` deadlocks permanently on `dirtyInit4pe`
     (`¬ CanCompleteFromEveryPrefix`, `¬ Completes`), proving `FlagsZero` is load-bearing.
   - Neg 3 (`d3_noCloseBar_ownRank_payload_race_client`): omitting L310 (`withCloseBar = false`)
     at `reach = .ownRank` with `K = 2` races on reused `payloadCell r0` (`DataRace`, `¬ DRF`,
     `¬ Safe`, `¬ ImplementsAll`), proving L310's `.ownRank` `RoundEdge` is load-bearing.
   - Direct contrast (`d3_dirty_init_three_way_contrast_client`): on the exact same `dirtyInit4pe`
     (`flagCell = 7`, exterior sentinel `= 97`), `sysZeroLaunch .ownRank` passes `Safe`, `DRF`,
     `Completes`, and `ImplementsAll`, while `noZeroLaunch .ownRank` deadlocks and `.plainZero`
     at `.ownRank` races.
-/

namespace VeriTile.Tests.D3K11FlagReuseOwnRank

open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuse
open VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuseOwnRank
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ## 1. Front-end lowering sanity check for `.sys` relaxed flag zeroing -/

theorem d3_sysZero_source_lowering_client :
    let r2 : Fin geom2x2.W := ⟨2, by decide⟩
    let r3 : Fin geom2x2.W := ⟨3, by decide⟩
    let t0 : Fin geom2x2.localWorldSize := ⟨0, by decide⟩
    let t1 : Fin geom2x2.localWorldSize := ⟨1, by decide⟩
    let b2 := d3SysZeroBody geom2x2.nnodes t1.val "signal_pad"
    let b3 := d3SysZeroBody geom2x2.nnodes t0.val "signal_pad"
    sourceCuts (d3SourceArgs r2 1) b2.start default 1 = some [srcSysZeroGroup r2 t1] ∧
    sourceCuts (d3SourceArgs r3 0) b3.start default 1 = some [srcSysZeroGroup r3 t0] ∧
    sourceCuts { d3SourceArgs r2 1 with signalRegion := fun _ => none } b2.start default 1 =
      some [(⟨d3Lane r2 1,
        .access .store (geom2x2.flagCell r2 t1) (.atomic .sys .relaxed),
        .store (.of .int 0)⟩, [])] ∧
    (MemCell.of .int 0).readAs .nat = none ∧
    (b2.start.prepare { d3SourceArgs r2 1 with signalRegion := fun _ => some (.nvshmem Bool.true) }
      default).isNone = Bool.true :=
  d3SysZero_source_cuts_4pe

/-! ## Shared 4-PE (`2 × 2`) Geometry Indices and Initial States -/

private def r0 : Fin geom2x2.W := ⟨0, by decide⟩
private def r1 : Fin geom2x2.W := ⟨1, by decide⟩
private def r2 : Fin geom2x2.W := ⟨2, by decide⟩
private def r3 : Fin geom2x2.W := ⟨3, by decide⟩
private def lp0 : Fin geom2x2.localWorldSize := ⟨0, by decide⟩
private def lp1 : Fin geom2x2.localWorldSize := ⟨1, by decide⟩

/-- Dirty 4-PE initial state: every K11 flag starts at `7`, payloads start stale at `555`,
and exterior sentinel `("sentinel", 0)` on rank 2 starts at `97`. -/
private noncomputable def dirtyInit4pe : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      | .global _, { name := "signal_pad" }, _ => .of .nat 7
      | .global _, { name := "payload" }, _ => .of .nat 555
      | .global 2, { name := "sentinel" }, 0 => .of .nat 97
      | _, _, _ => .of .nat 0 }

/-- Clean-flag 4-PE initial state: every K11 flag starts at `0` (`FlagsZero`), payloads start
stale at `555`, and exterior sentinel `("sentinel", 0)` on rank 2 starts at `97`. -/
private noncomputable def cleanInit4pe : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      | .global _, { name := "signal_pad" }, _ => .of .nat 0
      | .global _, { name := "payload" }, _ => .of .nat 555
      | .global 2, { name := "sentinel" }, 0 => .of .nat 97
      | _, _, _ => .of .nat 0 }

private theorem cleanInit4pe_flagsZero : FlagsZero geom2x2 cleanInit4pe := by
  intro r lp; rfl

/-! ## 2. Option 1 (`.sysAtomicZero`) at `ShmemReach.ownRank` from Dirty Flags (`= 7`) -/

/-- Concrete 2-launch 4-PE client for Option 1 (`sysZeroLaunch .ownRank`) from `dirtyInit4pe`:
verifies full judgment bundle, K11 zero-flag entry invariant, exact concrete numeric `obsCell`
readbacks across launches 0 and 1 on both nodes (`105/209`, `106/210`, `107/211`, `108/212`),
final `FlagsZero`, exterior sentinel `= 97` preservation, intra-node K11 `HB`, and inductive
reuse into 3 subsequent launches. -/
theorem d3_sysZero_ownRank_4pe_dirty_client :
    let l := sysZeroLaunch .ownRank geom2x2 2 putCellWrites
    let lNext := sysZeroLaunch .ownRank geom2x2 3 putCellWrites
    SoundLaunch l ∧
    DRF l dirtyInit4pe ∧
    Safe l dirtyInit4pe ∧
    CanCompleteFromEveryPrefix l dirtyInit4pe ∧
    Completes l dirtyInit4pe ∧
    ImplementsAll l dirtyInit4pe (D3OwnRankPost geom2x2 2 dirtyInit4pe) ∧
    (∀ sched f, Run l (l.initial dirtyInit4pe) sched f →
      ∀ (s : Fin geom2x2.W) (k : Nat), k < 2 → ∀ (t : Fin geom2x2.localWorldSize),
        f.pc (ctaAgent s) = some (.waiting (sendCasHead geom2x2 s t) (sendCasTail geom2x2 s t)
          (fun _ => k * ownRankStride .sysAtomicZero Bool.true geom2x2 +
            (zeroSteps .sysAtomicZero geom2x2 + 2 + t.val) + 1)) →
        (f.mem.cell (geom2x2.flagCell (geom2x2.peerOf s t) (geom2x2.localRankOf s))).readAs .nat = some 0) ∧
    ∃ sched final,
      Run l (l.initial dirtyInit4pe) sched final ∧
      Complete final ∧
      ¬ DataRace l final.history ∧
      FlagsZero geom2x2 final.mem ∧
      -- Node 0 concrete numeric readbacks (launch 0 & launch 1)
      final.mem.cell (geom2x2.obsCell r1 lp0 0) = .of .nat 105 ∧
      final.mem.cell (geom2x2.obsCell r1 lp0 1) = .of .nat 209 ∧
      final.mem.cell (geom2x2.obsCell r0 lp1 0) = .of .nat 106 ∧
      final.mem.cell (geom2x2.obsCell r0 lp1 1) = .of .nat 210 ∧
      -- Node 1 concrete numeric readbacks (launch 0 & launch 1)
      final.mem.cell (geom2x2.obsCell r3 lp0 0) = .of .nat 107 ∧
      final.mem.cell (geom2x2.obsCell r3 lp0 1) = .of .nat 211 ∧
      final.mem.cell (geom2x2.obsCell r2 lp1 0) = .of .nat 108 ∧
      final.mem.cell (geom2x2.obsCell r2 lp1 1) = .of .nat 212 ∧
      -- Exterior sentinel preserved byte-for-byte (`= 97`)
      final.mem.cell ⟨.global 2, "sentinel", 0⟩ = .of .nat 97 ∧
      -- Intra-node K11 HB in BOTH launch 0 and launch 1 on both nodes
      (∀ (k : Nat), k < 2 →
        (∃ iPre iSend iRecv iPost, iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
          HB l final.history (payloadCell r0) iPre iPost) ∧
        (∃ iPre iSend iRecv iPost, iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
          HB l final.history (payloadCell r3) iPre iPost)) ∧
      -- Inductive reuse into 3 subsequent launches
      ImplementsAll lNext final.mem (D3OwnRankPost geom2x2 3 final.mem) ∧
      CanCompleteFromEveryPrefix lNext final.mem ∧
      Completes lNext final.mem := by
  have hSound := sysZero_sound .ownRank geom2x2 2 putCellWrites
  have hDrf := sysZero_drf .ownRank geom2x2 2 putCellWrites dirtyInit4pe
  have hSafe := sysZero_safe .ownRank geom2x2 2 putCellWrites dirtyInit4pe
  have hEvery := sysZero_canCompleteFromEveryPrefix .ownRank geom2x2 2 putCellWrites dirtyInit4pe
  have hComp := sysZero_completes .ownRank geom2x2 2 putCellWrites dirtyInit4pe
  have hImpl := sysZero_implementsAll .ownRank geom2x2 2 putCellWrites dirtyInit4pe
  rcases hComp with ⟨sched, final, hrun, hdone, hnoRace⟩
  have hComp' : Completes (sysZeroLaunch .ownRank geom2x2 2 putCellWrites) dirtyInit4pe :=
    ⟨sched, final, hrun, hdone, hnoRace⟩
  obtain ⟨hFz, hObs, hExt⟩ := sysZero_post .ownRank geom2x2 2 putCellWrites dirtyInit4pe hrun hdone
  obtain ⟨_, hImplNext, hEveryNext, hCompNext⟩ :=
    sysZero_inductive_reuse .ownRank geom2x2 2 3 (by decide) putCellWrites dirtyInit4pe hrun hdone
  refine ⟨hSound, hDrf, hSafe, hEvery, hComp', hImpl,
    fun cs f hr s k hk t hat =>
      sysZero_flags_zero_at_k11_entry .ownRank geom2x2 2 putCellWrites dirtyInit4pe hr s k hk t hat,
    sched, final, hrun, hdone, hnoRace, hFz (by decide),
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hImplNext, hEveryNext, hCompNext⟩
  · have h1 : geom2x2.peerOf r1 lp0 = r0 := by decide
    have h2 : geom2x2.payloadVal r0 0 = 105 := by decide
    simpa [h1, h2] using hObs r1 lp0 0 (by decide)
  · have h1 : geom2x2.peerOf r1 lp0 = r0 := by decide
    have h2 : geom2x2.payloadVal r0 1 = 209 := by decide
    simpa [h1, h2] using hObs r1 lp0 1 (by decide)
  · have h1 : geom2x2.peerOf r0 lp1 = r1 := by decide
    have h2 : geom2x2.payloadVal r1 0 = 106 := by decide
    simpa [h1, h2] using hObs r0 lp1 0 (by decide)
  · have h1 : geom2x2.peerOf r0 lp1 = r1 := by decide
    have h2 : geom2x2.payloadVal r1 1 = 210 := by decide
    simpa [h1, h2] using hObs r0 lp1 1 (by decide)
  · have h1 : geom2x2.peerOf r3 lp0 = r2 := by decide
    have h2 : geom2x2.payloadVal r2 0 = 107 := by decide
    simpa [h1, h2] using hObs r3 lp0 0 (by decide)
  · have h1 : geom2x2.peerOf r3 lp0 = r2 := by decide
    have h2 : geom2x2.payloadVal r2 1 = 211 := by decide
    simpa [h1, h2] using hObs r3 lp0 1 (by decide)
  · have h1 : geom2x2.peerOf r2 lp1 = r3 := by decide
    have h2 : geom2x2.payloadVal r3 0 = 108 := by decide
    simpa [h1, h2] using hObs r2 lp1 0 (by decide)
  · have h1 : geom2x2.peerOf r2 lp1 = r3 := by decide
    have h2 : geom2x2.payloadVal r3 1 = 212 := by decide
    simpa [h1, h2] using hObs r2 lp1 1 (by decide)
  · have hsent := hExt ⟨.global 2, "sentinel", 0⟩
      (fun _ _ h => by simp [D3Geom.flagCell] at h)
      (fun _ h => by simp [payloadCell] at h)
      (fun _ _ _ _ h => by simp [D3Geom.obsCell] at h)
    simpa [dirtyInit4pe] using hsent
  · intro k hk
    obtain ⟨i1, i2, i3, i4, h12, h23, h34, _, _, _, _, _, _, _, hhb01⟩ :=
      sysZero_k11_hb_every_launch .ownRank geom2x2 2 putCellWrites dirtyInit4pe hrun hdone k hk r0 r1 (by decide) (payloadCell r0)
    obtain ⟨j1, j2, j3, j4, g12, g23, g34, _, _, _, _, _, _, _, hhb32⟩ :=
      sysZero_k11_hb_every_launch .ownRank geom2x2 2 putCellWrites dirtyInit4pe hrun hdone k hk r3 r2 (by decide) (payloadCell r3)
    exact ⟨⟨i1, i2, i3, i4, h12, h23, h34, hhb01⟩, ⟨j1, j2, j3, j4, g12, g23, g34, hhb32⟩⟩

/-! ## 3. Option 2 (`.noZero`) at `ShmemReach.ownRank` from Clean Initial Flags (`= 0`) -/

/-- Concrete 2-launch 4-PE client for Option 2 (`noZeroLaunch .ownRank`) from `cleanInit4pe`:
verifies full judgment bundle, K11 zero-flag entry invariant, exact concrete numeric `obsCell`
readbacks across launches 0 and 1 on both nodes, final `FlagsZero`, exterior sentinel `= 97`,
intra-node K11 `HB`, and inductive reuse into 3 subsequent launches. -/
theorem d3_noZero_ownRank_4pe_clean_client :
    let l := noZeroLaunch .ownRank geom2x2 2 putCellWrites
    let lNext := noZeroLaunch .ownRank geom2x2 3 putCellWrites
    SoundLaunch l ∧
    DRF l cleanInit4pe ∧
    Safe l cleanInit4pe ∧
    CanCompleteFromEveryPrefix l cleanInit4pe ∧
    Completes l cleanInit4pe ∧
    ImplementsAll l cleanInit4pe (D3OwnRankPost geom2x2 2 cleanInit4pe) ∧
    (∀ sched f, Run l (l.initial cleanInit4pe) sched f →
      ∀ (s : Fin geom2x2.W) (k : Nat), k < 2 → ∀ (t : Fin geom2x2.localWorldSize),
        f.pc (ctaAgent s) = some (.waiting (sendCasHead geom2x2 s t) (sendCasTail geom2x2 s t)
          (fun _ => k * ownRankStride .noZero Bool.true geom2x2 + (2 + t.val) + 1)) →
        (f.mem.cell (geom2x2.flagCell (geom2x2.peerOf s t) (geom2x2.localRankOf s))).readAs .nat = some 0) ∧
    ∃ sched final,
      Run l (l.initial cleanInit4pe) sched final ∧
      Complete final ∧
      ¬ DataRace l final.history ∧
      FlagsZero geom2x2 final.mem ∧
      -- Node 0 concrete numeric readbacks (launch 0 & launch 1)
      final.mem.cell (geom2x2.obsCell r1 lp0 0) = .of .nat 105 ∧
      final.mem.cell (geom2x2.obsCell r1 lp0 1) = .of .nat 209 ∧
      final.mem.cell (geom2x2.obsCell r0 lp1 0) = .of .nat 106 ∧
      final.mem.cell (geom2x2.obsCell r0 lp1 1) = .of .nat 210 ∧
      -- Node 1 concrete numeric readbacks (launch 0 & launch 1)
      final.mem.cell (geom2x2.obsCell r3 lp0 0) = .of .nat 107 ∧
      final.mem.cell (geom2x2.obsCell r3 lp0 1) = .of .nat 211 ∧
      final.mem.cell (geom2x2.obsCell r2 lp1 0) = .of .nat 108 ∧
      final.mem.cell (geom2x2.obsCell r2 lp1 1) = .of .nat 212 ∧
      -- Exterior sentinel preserved byte-for-byte (`= 97`)
      final.mem.cell ⟨.global 2, "sentinel", 0⟩ = .of .nat 97 ∧
      -- Intra-node K11 HB in BOTH launch 0 and launch 1 on both nodes
      (∀ (k : Nat), k < 2 →
        (∃ iPre iSend iRecv iPost, iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
          HB l final.history (payloadCell r0) iPre iPost) ∧
        (∃ iPre iSend iRecv iPost, iPre < iSend ∧ iSend < iRecv ∧ iRecv < iPost ∧
          HB l final.history (payloadCell r3) iPre iPost)) ∧
      -- Inductive reuse into 3 subsequent launches (FlagsZero preserved!)
      ImplementsAll lNext final.mem (D3OwnRankPost geom2x2 3 final.mem) ∧
      CanCompleteFromEveryPrefix lNext final.mem ∧
      Completes lNext final.mem := by
  have hSound := noZero_sound .ownRank geom2x2 2 putCellWrites
  have hDrf := noZero_drf .ownRank geom2x2 2 putCellWrites cleanInit4pe cleanInit4pe_flagsZero
  have hSafe := noZero_safe .ownRank geom2x2 2 putCellWrites cleanInit4pe cleanInit4pe_flagsZero
  have hEvery := noZero_canCompleteFromEveryPrefix .ownRank geom2x2 2 putCellWrites cleanInit4pe cleanInit4pe_flagsZero
  have hComp := noZero_completes .ownRank geom2x2 2 putCellWrites cleanInit4pe cleanInit4pe_flagsZero
  have hImpl := noZero_implementsAll .ownRank geom2x2 2 putCellWrites cleanInit4pe cleanInit4pe_flagsZero
  rcases hComp with ⟨sched, final, hrun, hdone, hnoRace⟩
  have hComp' : Completes (noZeroLaunch .ownRank geom2x2 2 putCellWrites) cleanInit4pe :=
    ⟨sched, final, hrun, hdone, hnoRace⟩
  obtain ⟨hFz, hObs, hExt⟩ :=
    noZero_post .ownRank geom2x2 2 putCellWrites cleanInit4pe cleanInit4pe_flagsZero hrun hdone
  obtain ⟨_, hImplNext, hEveryNext, hCompNext⟩ :=
    noZero_inductive_reuse .ownRank geom2x2 2 3 (by decide) putCellWrites cleanInit4pe
      cleanInit4pe_flagsZero hrun hdone
  refine ⟨hSound, hDrf, hSafe, hEvery, hComp', hImpl,
    fun cs f hr s k hk t hat =>
      noZero_flags_zero_at_k11_entry .ownRank geom2x2 2 putCellWrites cleanInit4pe
        cleanInit4pe_flagsZero hr s k hk t hat,
    sched, final, hrun, hdone, hnoRace, hFz (by decide),
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hImplNext, hEveryNext, hCompNext⟩
  · have h1 : geom2x2.peerOf r1 lp0 = r0 := by decide
    have h2 : geom2x2.payloadVal r0 0 = 105 := by decide
    simpa [h1, h2] using hObs r1 lp0 0 (by decide)
  · have h1 : geom2x2.peerOf r1 lp0 = r0 := by decide
    have h2 : geom2x2.payloadVal r0 1 = 209 := by decide
    simpa [h1, h2] using hObs r1 lp0 1 (by decide)
  · have h1 : geom2x2.peerOf r0 lp1 = r1 := by decide
    have h2 : geom2x2.payloadVal r1 0 = 106 := by decide
    simpa [h1, h2] using hObs r0 lp1 0 (by decide)
  · have h1 : geom2x2.peerOf r0 lp1 = r1 := by decide
    have h2 : geom2x2.payloadVal r1 1 = 210 := by decide
    simpa [h1, h2] using hObs r0 lp1 1 (by decide)
  · have h1 : geom2x2.peerOf r3 lp0 = r2 := by decide
    have h2 : geom2x2.payloadVal r2 0 = 107 := by decide
    simpa [h1, h2] using hObs r3 lp0 0 (by decide)
  · have h1 : geom2x2.peerOf r3 lp0 = r2 := by decide
    have h2 : geom2x2.payloadVal r2 1 = 211 := by decide
    simpa [h1, h2] using hObs r3 lp0 1 (by decide)
  · have h1 : geom2x2.peerOf r2 lp1 = r3 := by decide
    have h2 : geom2x2.payloadVal r3 0 = 108 := by decide
    simpa [h1, h2] using hObs r2 lp1 0 (by decide)
  · have h1 : geom2x2.peerOf r2 lp1 = r3 := by decide
    have h2 : geom2x2.payloadVal r3 1 = 212 := by decide
    simpa [h1, h2] using hObs r2 lp1 1 (by decide)
  · have hsent := hExt ⟨.global 2, "sentinel", 0⟩
      (fun _ _ h => by simp [D3Geom.flagCell] at h)
      (fun _ h => by simp [payloadCell] at h)
      (fun _ _ _ _ h => by simp [D3Geom.obsCell] at h)
    simpa [cleanInit4pe] using hsent
  · intro k hk
    obtain ⟨i1, i2, i3, i4, h12, h23, h34, _, _, _, _, _, _, _, hhb01⟩ :=
      noZero_k11_hb_every_launch .ownRank geom2x2 2 putCellWrites cleanInit4pe
        cleanInit4pe_flagsZero hrun hdone k hk r0 r1 (by decide) (payloadCell r0)
    obtain ⟨j1, j2, j3, j4, g12, g23, g34, _, _, _, _, _, _, _, hhb32⟩ :=
      noZero_k11_hb_every_launch .ownRank geom2x2 2 putCellWrites cleanInit4pe
        cleanInit4pe_flagsZero hrun hdone k hk r3 r2 (by decide) (payloadCell r3)
    exact ⟨⟨i1, i2, i3, i4, h12, h23, h34, hhb01⟩, ⟨j1, j2, j3, j4, g12, g23, g34, hhb32⟩⟩

/-! ## 4. Three Must-Fail Negative Controls at `ShmemReach.ownRank` + Dirty-Init Contrast -/

/-- Negative Control 1 client: `.plainZero` at `ShmemReach.ownRank` has an explicit signed
`DataRace` on `geom2x2.flagCell r0 lp1`, plus `¬ DRF`, `¬ Safe`, `¬ ImplementsAll`. -/
theorem d3_plainZero_ownRank_race_client :
    let l := d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank geom2x2 2 putCellWrites
    (∃ sched f i j x y,
      Run l (l.initial dirtyInit4pe) sched f ∧
      i < j ∧ f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access (geom2x2.flagCell r0 (geom2x2.localRankOf r1)) .store .plain ∧
      y.access (geom2x2.flagCell r0 (geom2x2.localRankOf r1)) .load (.atomic .sys .relaxed) ∧
      ¬ Mode.AtomicFor x.owner y.owner .plain (.atomic .sys .relaxed) ∧
      ¬ HB l f.history (geom2x2.flagCell r0 (geom2x2.localRankOf r1)) i j ∧
      DataRace l f.history) ∧
    ¬ DRF l dirtyInit4pe ∧ ¬ Safe l dirtyInit4pe ∧ ∀ Post, ¬ ImplementsAll l dirtyInit4pe Post :=
  plainZero_ownRank_race_and_not_drf geom2x2 (by decide) 2 (by decide) putCellWrites dirtyInit4pe

/-- Negative Control 2 client: `.noZero` at `ShmemReach.ownRank` deadlocks on `dirtyInit4pe`
(`flagCell = 7 ≠ 0`): `¬ CanCompleteFromEveryPrefix` and `¬ Completes`. -/
theorem d3_noZero_dirty_deadlock_client :
    ¬ CanCompleteFromEveryPrefix (noZeroLaunch .ownRank geom2x2 2 putCellWrites) dirtyInit4pe ∧
    ¬ Completes (noZeroLaunch .ownRank geom2x2 2 putCellWrites) dirtyInit4pe :=
  noZero_dirty_init_deadlocks geom2x2 2 (by decide) putCellWrites dirtyInit4pe r0
    (by decide)

/-- Negative Control 3 client: omitting L310 (`withCloseBar = false`) at `ShmemReach.ownRank`
with `K = 2` causes an explicit signed `DataRace` on reused `payloadCell r0`, plus
`¬ DRF`, `¬ Safe`, `¬ ImplementsAll`. -/
theorem d3_noCloseBar_ownRank_payload_race_client :
    let l := d3ReuseOwnRankLaunch .sysAtomicZero Bool.false .ownRank geom2x2 2 putCellWrites
    (∃ sched f i j x y,
      Run l (l.initial dirtyInit4pe) sched f ∧
      i < j ∧ f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access (payloadCell r0) .load .plain ∧
      y.access (payloadCell r0) .store .plain ∧
      ¬ Mode.AtomicFor x.owner y.owner .plain .plain ∧
      ¬ HB l f.history (payloadCell r0) i j ∧
      DataRace l f.history) ∧
    ¬ DRF l dirtyInit4pe ∧ ¬ Safe l dirtyInit4pe ∧ ∀ Post, ¬ ImplementsAll l dirtyInit4pe Post :=
  noCloseBar_ownRank_payload_race geom2x2 (by decide) 2 (by decide) putCellWrites dirtyInit4pe

/-- Direct three-way contrast on the EXACT SAME dirty initial state `dirtyInit4pe` (`flagCell = 7`,
exterior sentinel `= 97`) strictly at `ShmemReach.ownRank`:
- Option 1 (`sysZeroLaunch .ownRank`) passes `Safe`, `DRF`, `Completes`, `ImplementsAll`;
- Option 2 (`noZeroLaunch .ownRank`) deadlocks (`¬ CanCompleteFromEveryPrefix`, `¬ Completes`);
- Plain zeroing (`.plainZero`, `.ownRank`) races (`¬ DRF`, `¬ Safe`, `¬ ImplementsAll`). -/
theorem d3_dirty_init_three_way_contrast_client :
    let lSys := sysZeroLaunch .ownRank geom2x2 2 putCellWrites
    let lNoZ := noZeroLaunch .ownRank geom2x2 2 putCellWrites
    let lPln := d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank geom2x2 2 putCellWrites
    Safe lSys dirtyInit4pe ∧
    DRF lSys dirtyInit4pe ∧
    Completes lSys dirtyInit4pe ∧
    ImplementsAll lSys dirtyInit4pe (D3OwnRankPost geom2x2 2 dirtyInit4pe) ∧
    ¬ CanCompleteFromEveryPrefix lNoZ dirtyInit4pe ∧
    ¬ Completes lNoZ dirtyInit4pe ∧
    ¬ DRF lPln dirtyInit4pe ∧
    ¬ Safe lPln dirtyInit4pe ∧
    (∀ Post, ¬ ImplementsAll lPln dirtyInit4pe Post) := by
  refine ⟨sysZero_safe .ownRank geom2x2 2 putCellWrites dirtyInit4pe,
    sysZero_drf .ownRank geom2x2 2 putCellWrites dirtyInit4pe,
    sysZero_completes .ownRank geom2x2 2 putCellWrites dirtyInit4pe,
    sysZero_implementsAll .ownRank geom2x2 2 putCellWrites dirtyInit4pe,
    d3_noZero_dirty_deadlock_client.1,
    d3_noZero_dirty_deadlock_client.2,
    d3_plainZero_ownRank_race_client.2.1,
    d3_plainZero_ownRank_race_client.2.2.1,
    d3_plainZero_ownRank_race_client.2.2.2⟩

/-! ## 5. Axiom & Trust-Assumption Audit -/

#axiomsClean d3_sysZero_source_lowering_client
#axiomsClean d3_sysZero_ownRank_4pe_dirty_client
#axiomsClean d3_noZero_ownRank_4pe_clean_client
#axiomsClean d3_plainZero_ownRank_race_client
#axiomsClean d3_noZero_dirty_deadlock_client
#axiomsClean d3_noCloseBar_ownRank_payload_race_client
#axiomsClean d3_dirty_init_three_way_contrast_client

#print_trust_assumptions d3_sysZero_source_lowering_client
#print_trust_assumptions d3_sysZero_ownRank_4pe_dirty_client
#print_trust_assumptions d3_noZero_ownRank_4pe_clean_client
#print_trust_assumptions d3_plainZero_ownRank_race_client
#print_trust_assumptions d3_noZero_dirty_deadlock_client
#print_trust_assumptions d3_noCloseBar_ownRank_payload_race_client
#print_trust_assumptions d3_dirty_init_three_way_contrast_client

end VeriTile.Tests.D3K11FlagReuseOwnRank
