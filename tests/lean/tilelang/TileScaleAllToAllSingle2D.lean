import bench.tilelang.moe.all_to_all_single_2d.Proofs
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Public client for TileScale `all_to_all_single_2d` (K-M.14, `#193`). Zero `open private`.

Exercises every public theorem of `bench.tilelang.moe.all_to_all_single_2d`:
1. Verbatim `tilescale { ... }` quotations (`sendProgram`, `recvProgram`), E-TS5
   `noncoherentLoadsAccepted` checks, and AST-extracted §5.5 lowering checks
   (`Scale.Mem.lower`, `Scale.Comm.lowerWait`, `Rows.TileScale.«put_block»`).
2. Concrete two-rank asymmetric execution (`W = 2, M = 3, H = 2`, splits `[[1, 2], [3, 0]]`,
   distinct non-zero BF16-representable payloads `[11, 13, 17, 19, 23, 29]` on rank 0 and
   `[31, 37, 41, 43, 47, 53]` on rank 1) under TileScale's single-node peer-visible memory
   (`reach := .global`, E-TS1): proves `SoundLaunch`, `DRF`, `CanCompleteFromEveryPrefix`,
   `Completes`, `ImplementsAll`, exact post-exchange BF16 outputs across all 4 rows of rank 0
   and both rows of rank 1, `sync_flags` and `done_flags` completion (`= 1`), exterior
   sentinel preservation (`97`, `101`), and unused output tail preservation (`0`).
3. Two must-fail negative controls:
   - `negative_dropped_wait_breaks_drf_and_output`: omitting `T.wait_eq` on `sync_flags`
     yields a completed two-rank run with a concrete `DataRace` (`¬ DRF`) and stale output
     `0 ≠ 17`, violating signed S7 `AllToAllV`.
   - `negative_gpu_scope_breaks_drf`: weakening `scope="sys"` to `scope="gpu"` yields a
     completed two-rank run with a concrete cross-rank `DataRace` (`¬ DRF`) even when all
     senders finish before any receiver starts. -/

namespace VeriTile.Tests.TileScaleAllToAllSingle2D
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleAllToAllSingle2D

/-! ## 1. Verbatim `tilescale { ... }` frontend & §5.5 primitive lowering witness -/

theorem frontend_and_lowering_witness :
    let r0 : Fin 2 := ⟨0, by decide⟩
    let r1 : Fin 2 := ⟨1, by decide⟩
    let flag0 : Addr := syncFlagAddr r1 r0
    let src0 : Addr := twoRankParams.sendCell r0 r1 0
    let dst0 : Addr := twoRankParams.recvCell r0 r1 0
    let stArgs : Args :=
      { issuer := sendAgent twoRankParams r0 r1
        cells := [flag0], src := [], dst := [], word := flag0, value := 1 }
    let waitArgs : Args :=
      { issuer := recvAgent twoRankParams r1 r0
        cells := [], src := [], dst := [], word := flag0, value := 1 }
    let copyArgs : Args :=
      { issuer := sendAgent twoRankParams r0 r1
        cells := [], src := [src0], dst := [dst0], word := flag0, value := 0 }
    sendProgram.noncoherentLoadsAccepted = Bool.true ∧
    recvProgram.noncoherentLoadsAccepted = Bool.true ∧
    (programInvokes sendProgram).map Prod.fst = [`T.put_block, `T.sync_threads, `T.st] ∧
    (programInvokes recvProgram).map Prod.fst =
      [`T.wait_eq, `T.sync_threads, `T.put_block, `T.sync_threads, `T.st, `T.wait_eq] ∧
    ((programInvokes sendProgram).filter (·.1 == `T.st)).map (fun p => lowerParsedSt p.2 stArgs) =
      [some (.lanes [[.access .store flag0 (.atomic .sys .release)]])] ∧
    ((programInvokes recvProgram).filter (·.1 == `T.wait_eq)).map
        (fun p => lowerParsedWaitEq p.2 waitArgs) =
      [some (.events [.wait (.word flag0) .eq 1 (.atomic .sys .acquire)]),
       some (.events [.wait (.word flag0) .eq 1 (.atomic .sys .acquire)])] ∧
    Rows.TileScale.«put_block».instantiate copyArgs =
      some (.lanes [[.access .load src0 .plain, .access .store dst0 .plain]]) ∧
    SyncEdge .ownRank dst0
      (sendAgent twoRankParams r0 r1,
        .access .store flag0 (.atomic .sys .release))
      (recvAgent twoRankParams r1 r0,
        .wait (.word flag0) .eq 1 (.atomic .sys .acquire)) ∧
    ¬ SyncEdge .global dst0
      (sendAgent twoRankParams r0 r1,
        .access .store flag0 (.atomic .gpu .release))
      (recvAgent twoRankParams r1 r0,
        .wait (.word flag0) .eq 1 (.atomic .gpu .acquire)) := by
  have hnc := programs_noncoherent_ok
  have hsync := parsed_sync_calls_lower
    (syncFlagAddr (⟨1, by decide⟩ : Fin 2) ⟨0, by decide⟩)
    (sendAgent twoRankParams ⟨0, by decide⟩ ⟨1, by decide⟩)
  have hsyncR := parsed_sync_calls_lower
    (syncFlagAddr (⟨1, by decide⟩ : Fin 2) ⟨0, by decide⟩)
    (recvAgent twoRankParams ⟨1, by decide⟩ ⟨0, by decide⟩)
  refine ⟨hnc.1, hnc.2.2.2.1, sendProgram_calls_shape, recvProgram_calls_shape,
    hsync.1, hsyncR.2.2,
    put_block_lowers_to_plain_ld_st _ rfl,
    sys_st_wait_syncEdge .ownRank _ _ _ _,
    gpu_st_wait_crossRank_no_syncEdge .global _ _ (by decide)⟩

/-! ## 2. Concrete two-rank asymmetric interpreter witness (`W = 2, M = 3, H = 2`) -/

private theorem twoRank_sentinel0_untouched :
    ¬ IsTouched twoRankParams ⟨.global 0, "sentinel", 0⟩ := by
  rintro (⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩) <;>
    (have := congrArg Addr.region h; simp [Params.recvCell, recvAddr,
      Params.outCell, outAddr, syncFlagAddr, doneFlagAddr] at this)

private theorem twoRank_sentinel1_untouched :
    ¬ IsTouched twoRankParams ⟨.global 1, "sentinel", 0⟩ := by
  rintro (⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩) <;>
    (have := congrArg Addr.region h; simp [Params.recvCell, recvAddr,
      Params.outCell, outAddr, syncFlagAddr, doneFlagAddr] at this)

private theorem twoRank_tail_r1_untouched :
    ¬ IsTouched twoRankParams ⟨.global 1, "output", 4⟩ := by
  rintro (⟨_, _, _, _, h⟩ | ⟨d, s, k, hk, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩)
  · have := congrArg Addr.region h; simp [Params.recvCell, recvAddr] at this
  · simp only [Params.outCell, outAddr, Addr.mk.injEq, Space.global.injEq] at h
    rcases h with ⟨hd, _, hoff⟩
    (fin_cases d <;> fin_cases s <;>
      simp [twoRankParams, twoRankCounts, Params.recvOffset, prefixSum] at hd hk hoff); omega
  · have := congrArg Addr.region h; simp [syncFlagAddr] at this
  · have := congrArg Addr.region h; simp [doneFlagAddr] at this

/-- Two-rank asymmetric TileScale `all_to_all_single_2d` witness (`W = 2, M = 3, H = 2`,
splits `[[1, 2], [3, 0]]`, non-zero distinct BF16 payloads across both ranks) using
`Examples.writes` (`DistState.putCell`):
proves `SoundLaunch`, `DRF`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`,
exact post-exchange outputs on BOTH ranks, `sync_flags`/`done_flags` completion (`= 1`),
and sentinel + output-tail frame preservation. -/
theorem twoRank_asymmetric_witness :
    let l := launch twoRankParams Examples.writes
    SoundLaunch l ∧
    DRF l twoRankInit ∧
    CanCompleteFromEveryPrefix l twoRankInit ∧
    Completes l twoRankInit ∧
    ImplementsAll l twoRankInit (Post twoRankParams twoRankInit) ∧
    ∃ sched final, Run l (l.initial twoRankInit) sched final ∧
      Complete final ∧
      ¬ DataRace l final.history ∧
      -- Rank 0 compact output (4 rows: 1 self-row from rank 0 + 3 rows from rank 1)
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (0, ⟨0, by decide⟩) = 11 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (0, ⟨1, by decide⟩) = 13 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (1, ⟨0, by decide⟩) = 31 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (1, ⟨1, by decide⟩) = 37 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (2, ⟨0, by decide⟩) = 41 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (2, ⟨1, by decide⟩) = 43 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (3, ⟨0, by decide⟩) = 47 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (3, ⟨1, by decide⟩) = 53 ∧
      -- Rank 1 compact output (2 rows: 2 rows from rank 0 + 0 rows from rank 1)
      tensor (W := 2) (H := 2) final.mem "output" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 17 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨1, by decide⟩ (0, ⟨1, by decide⟩) = 19 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨1, by decide⟩ (1, ⟨0, by decide⟩) = 23 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨1, by decide⟩ (1, ⟨1, by decide⟩) = 29 ∧
      -- All sync_flags and done_flags completed (= 1) on both ranks
      final.mem.cell (syncFlagAddr (⟨0, by decide⟩ : Fin 2) ⟨0, by decide⟩) = .of .nat 1 ∧
      final.mem.cell (syncFlagAddr (⟨0, by decide⟩ : Fin 2) ⟨1, by decide⟩) = .of .nat 1 ∧
      final.mem.cell (syncFlagAddr (⟨1, by decide⟩ : Fin 2) ⟨0, by decide⟩) = .of .nat 1 ∧
      final.mem.cell (syncFlagAddr (⟨1, by decide⟩ : Fin 2) ⟨1, by decide⟩) = .of .nat 1 ∧
      final.mem.cell (doneFlagAddr (⟨0, by decide⟩ : Fin 2) ⟨0, by decide⟩) = .of .nat 1 ∧
      final.mem.cell (doneFlagAddr (⟨0, by decide⟩ : Fin 2) ⟨1, by decide⟩) = .of .nat 1 ∧
      final.mem.cell (doneFlagAddr (⟨1, by decide⟩ : Fin 2) ⟨0, by decide⟩) = .of .nat 1 ∧
      final.mem.cell (doneFlagAddr (⟨1, by decide⟩ : Fin 2) ⟨1, by decide⟩) = .of .nat 1 ∧
      -- Frame preservation: exterior sentinels on both ranks and unused output tail on rank 1
      final.mem.cell ⟨.global 0, "sentinel", 0⟩ = .of .bf16 (some 97) ∧
      final.mem.cell ⟨.global 1, "sentinel", 0⟩ = .of .bf16 (some 101) ∧
      final.mem.cell ⟨.global 1, "output", 4⟩ = .of .bf16 (some 0) := by
  obtain ⟨hSound, hDRF, _, hEvery, hComp, hImpl⟩ :=
    launch_correct twoRankParams twoRankParams_cap (by decide) Examples.writes
      twoRankInit twoRankInit_fresh
  obtain ⟨sched, final, hrun, hdone, hnoRace⟩ := hComp
  obtain ⟨_, hS7_compact, _, _, hFlags, hFrame⟩ := hImpl.2 sched final hrun hdone
  refine ⟨hSound, hDRF, hEvery, ⟨sched, final, hrun, hdone, hnoRace⟩, hImpl,
    sched, final, hrun, hdone, hnoRace, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    (hFlags ⟨0, by decide⟩ ⟨0, by decide⟩).1, (hFlags ⟨0, by decide⟩ ⟨1, by decide⟩).1,
    (hFlags ⟨1, by decide⟩ ⟨0, by decide⟩).1, (hFlags ⟨1, by decide⟩ ⟨1, by decide⟩).1,
    (hFlags ⟨0, by decide⟩ ⟨0, by decide⟩).2, (hFlags ⟨0, by decide⟩ ⟨1, by decide⟩).2,
    (hFlags ⟨1, by decide⟩ ⟨0, by decide⟩).2, (hFlags ⟨1, by decide⟩ ⟨1, by decide⟩).2,
    by simpa [twoRankInit] using hFrame _ twoRank_sentinel0_untouched,
    by simpa [twoRankInit] using hFrame _ twoRank_sentinel1_untouched,
    by simpa [twoRankInit] using hFrame _ twoRank_tail_r1_untouched⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨0, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨0, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨1, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨1, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨1, by decide⟩ ⟨0, by decide⟩ 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨1, by decide⟩ ⟨0, by decide⟩ 1 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨1, by decide⟩ ⟨0, by decide⟩ 2 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨1, by decide⟩ ⟨0, by decide⟩ 2 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨0, by decide⟩ ⟨1, by decide⟩ 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7_compact ⟨0, by decide⟩ ⟨1, by decide⟩ 1 (by decide) ⟨1, by decide⟩

/-! ## 3. Must-fail negative controls -/

/-- Negative control 1: dropping `T.wait_eq(sync_flags[pid], 1, ...)` yields a completed
two-rank run with BOTH a concrete `DataRace` (`¬ DRF`) AND stale output `0 ≠ 17`,
violating signed S7 `AllToAllV`. -/
theorem negative_dropped_wait_breaks_drf_and_output :
    let l := noWaitLaunch negParams Examples.writes
    ∃ sched final, Run l (l.initial negInit) sched final ∧
      Complete final ∧
      DataRace l final.history ∧
      ¬ DRF l negInit ∧
      tensor (W := 2) (H := 1) final.mem "output" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 0 ∧
      tensor (W := 2) (H := 1) negInit "send_buf" ⟨0, by decide⟩ (1, ⟨0, by decide⟩) = 17 ∧
      ¬ AllToAllV negParams.compactLayout (tensor (W := 2) (H := 1) negInit "send_buf")
          (tensor (W := 2) (H := 1) final.mem "output") :=
  noWait_dataRace_and_wrong_output Examples.writes

/-- Negative control 2: weakening `scope="sys"` to `scope="gpu"` yields a completed
two-rank run with a concrete cross-rank `DataRace` (`¬ DRF`) even when all senders finish
before any receiver starts. -/
theorem negative_gpu_scope_breaks_drf :
    let l := gpuScopeLaunch negParams Examples.writes
    ∃ sched final, Run l (l.initial negInit) sched final ∧
      Complete final ∧
      DataRace l final.history ∧
      ¬ DRF l negInit :=
  gpuScope_no_syncEdge_and_dataRace Examples.writes

/-! ## 4. Axiom and trust-assumption pinning (100% of audited theorems) -/

#axiomsClean frontend_and_lowering_witness
#axiomsClean twoRank_asymmetric_witness
#axiomsClean negative_dropped_wait_breaks_drf_and_output
#axiomsClean negative_gpu_scope_breaks_drf

/--
info: Trust assumptions used by frontend_and_lowering_witness:
  none
-/
#guard_msgs in #print_trust_assumptions frontend_and_lowering_witness

/--
info: Trust assumptions used by twoRank_asymmetric_witness:
  none
-/
#guard_msgs in #print_trust_assumptions twoRank_asymmetric_witness

/--
info: Trust assumptions used by negative_dropped_wait_breaks_drf_and_output:
  none
-/
#guard_msgs in #print_trust_assumptions negative_dropped_wait_breaks_drf_and_output

/--
info: Trust assumptions used by negative_gpu_scope_breaks_drf:
  none
-/
#guard_msgs in #print_trust_assumptions negative_gpu_scope_breaks_drf

end VeriTile.Tests.TileScaleAllToAllSingle2D
