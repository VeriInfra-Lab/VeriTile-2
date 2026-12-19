import bench.equiv.moe_all_to_all.Negative
import bench.tilelang.moe.all_to_all_single_2d_proof.Check
import Mathlib.Tactic.FinCases

/-! Concrete multi-rank positive witnesses and negative controls for
Triton-distributed D1 ≡ TileScale `all_to_all_single_2d` (`#194`, K-M.15).
Zero `open private`, zero staging imports, zero `CountingEdge`s.

1. `twoRank_triton_tilescale_equiv`: 2-rank asymmetric witness (`W = 2, M = 3, H = 2`,
   splits `[[1, 2], [3, 0]]`, distinct nonzero BF16 payloads across both ranks) proving
   V0.1 `DistEquiv`, V2.2 `DistCrossFrontendEquiv`, and matching exact post-exchange
   BF16 values + exterior sentinels (`97`, `101`) across both launches.
2. `threeRank_triton_tilescale_equiv`: 3-rank asymmetric witness (`W = 3, M = 2, H = 2`,
   splits `[[1, 2, 0], [0, 1, 2], [2, 0, 1]]`, distinct nonzero BF16 payloads across
   all 3 ranks) proving V0.1 `DistEquiv`, V2.2 `DistCrossFrontendEquiv`, and matching
   exact post-exchange BF16 values + exterior sentinel (`103`) across all 3 ranks.
3. `negative_wait_removed_witness`: concrete instantiation of wait-removed TileScale
   failing `DistEquiv` and `DistCrossFrontendEquiv` against Triton-distributed D1.
4. `negative_misrouted_witness`: concrete instantiation of safe/DRF misrouted
   TileScale failing `DistEquiv` and `DistCrossFrontendEquiv` against Triton-distributed D1. -/

namespace VeriTile.Bench.Equiv.MoeAllToAll.Check
open VeriTile.Dist VeriTile.Dist.Protocol VeriTile.Equiv VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.TileScaleAllToAllSingle2D
open VeriTile.Bench.TileScaleAllToAllSingle2DProof
open VeriTile.Bench.TileScaleAllToAllSingle2DProof.Check
open VeriTile.Bench.Equiv.MoeAllToAll
open VeriTile.Bench.Equiv.MoeAllToAll.Negative

/-! ## 1. Two-rank asymmetric Triton-distributed ≡ TileScale witness (`W = 2, M = 3, H = 2`) -/

/-- Concrete 2-rank asymmetric equivalence witness (`W = 2, M = 3, H = 2`, splits `[[1, 2], [3, 0]]`)
using `Examples.writes` (`DistState.putCell`). -/
theorem twoRank_triton_tilescale_equiv
    (hOrder : ∀ r : Fin 2,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let lT := SingleCallLaunch twoRankParamsD1 Examples.writes
    let lS := launch (toTSParams twoRankParamsD1) Examples.writes
    DistEquiv lT lS sharedTwoRankInit observeAllObservable ∧
    DistEquiv lT lS sharedTwoRankInit (observeS7Tensors twoRankParamsD1) ∧
    DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
      ⟨twoRankParamsD1, Examples.writes⟩
      ⟨twoRankParamsD1, defaultSyncConfig, Examples.writes⟩ sharedTwoRankInit ∧
    ∃ schedT fT schedS fS,
      Run lT (lT.initial sharedTwoRankInit) schedT fT ∧ Complete fT ∧
      Run lS (lS.initial sharedTwoRankInit) schedS fS ∧ Complete fS ∧
      fT.mem.cell ⟨.global 0, "output", 0⟩ = .of .bf16 (some 11) ∧
      fS.mem.cell ⟨.global 0, "output", 0⟩ = .of .bf16 (some 11) ∧
      fT.mem.cell ⟨.global 0, "output", 7⟩ = .of .bf16 (some 53) ∧
      fS.mem.cell ⟨.global 0, "output", 7⟩ = .of .bf16 (some 53) ∧
      fT.mem.cell ⟨.global 1, "output", 0⟩ = .of .bf16 (some 17) ∧
      fS.mem.cell ⟨.global 1, "output", 0⟩ = .of .bf16 (some 17) ∧
      fT.mem.cell ⟨.global 1, "output", 3⟩ = .of .bf16 (some 29) ∧
      fS.mem.cell ⟨.global 1, "output", 3⟩ = .of .bf16 (some 29) ∧
      fT.mem.cell ⟨.global 0, "sentinel", 0⟩ = .of .bf16 (some 97) ∧
      fS.mem.cell ⟨.global 0, "sentinel", 0⟩ = .of .bf16 (some 97) ∧
      fT.mem.cell ⟨.global 1, "sentinel", 0⟩ = .of .bf16 (some 101) ∧
      fS.mem.cell ⟨.global 1, "sentinel", 0⟩ = .of .bf16 (some 101) := by
  obtain ⟨_, _, _, _, hCompT, hCompS, hImplT, _, hDEAll, _, _, hDES7, hCF⟩ :=
    triton_tilescale_all_to_all_equiv_bundle twoRankParamsD1 twoRankParamsD1_cap (by decide)
      Examples.writes sharedTwoRankInit sharedTwoRankInit_shared hOrder
  obtain ⟨schedT, fT, hrunT, hdoneT, _⟩ := hCompT
  obtain ⟨schedS, fS, hrunS, hdoneS, _⟩ := hCompS
  have hAgree := (triton_tilescale_all_to_all_cell_equiv twoRankParamsD1 twoRankParamsD1_cap
    (by decide) Examples.writes sharedTwoRankInit sharedTwoRankInit_shared hOrder
    hrunT hdoneT hrunS hdoneS).1
  obtain ⟨_, _, hOutT, _, hFrameT⟩ := hImplT.2 schedT fT hrunT hdoneT
  have h00 : fT.mem.cell ⟨.global 0, "output", 0⟩ = .of .bf16 (some 11) := by
    simpa [twoRankParamsD1, twoRankCounts,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr, sharedTwoRankInit]
      using hOutT ⟨0, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  have h07 : fT.mem.cell ⟨.global 0, "output", 7⟩ = .of .bf16 (some 53) := by
    simpa [twoRankParamsD1, twoRankCounts,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr, sharedTwoRankInit]
      using hOutT ⟨1, by decide⟩ ⟨0, by decide⟩ 2 (by decide) ⟨1, by decide⟩
  have h10 : fT.mem.cell ⟨.global 1, "output", 0⟩ = .of .bf16 (some 17) := by
    simpa [twoRankParamsD1, twoRankCounts,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr, sharedTwoRankInit]
      using hOutT ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  have h13 : fT.mem.cell ⟨.global 1, "output", 3⟩ = .of .bf16 (some 29) := by
    simpa [twoRankParamsD1, twoRankCounts,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr, sharedTwoRankInit]
      using hOutT ⟨0, by decide⟩ ⟨1, by decide⟩ 1 (by decide) ⟨1, by decide⟩
  have hs0 : fT.mem.cell ⟨.global 0, "sentinel", 0⟩ = .of .bf16 (some 97) := by
    have hf := hFrameT ⟨.global 0, "sentinel", 0⟩
      (fun _ _ _ _ h => by have := congrArg Addr.region h; simp [VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvCell, VeriTile.Bench.MoeAllToAllSingle2D.Layout.recvAddr] at this)
      (fun _ _ _ _ _ _ h => by have := congrArg Addr.region h; simp [VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr] at this)
      (fun _ h => by have := congrArg Addr.region h; simp [HostBarrier.midMarker] at this)
    simpa [sharedTwoRankInit] using hf
  have hs1 : fT.mem.cell ⟨.global 1, "sentinel", 0⟩ = .of .bf16 (some 101) := by
    have hf := hFrameT ⟨.global 1, "sentinel", 0⟩
      (fun _ _ _ _ h => by have := congrArg Addr.region h; simp [VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvCell, VeriTile.Bench.MoeAllToAllSingle2D.Layout.recvAddr] at this)
      (fun _ _ _ _ _ _ h => by have := congrArg Addr.region h; simp [VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr] at this)
      (fun _ h => by have := congrArg Addr.region h; simp [HostBarrier.midMarker] at this)
    simpa [sharedTwoRankInit] using hf
  have hObsOut : ∀ r off, IsObservableAddr ⟨.global r, "output", off⟩ := fun _ _ h => by
    rcases h with h | h | h <;> simp at h
  have hObsSent : ∀ r, IsObservableAddr ⟨.global r, "sentinel", 0⟩ := fun _ h => by
    rcases h with h | h | h <;> simp at h
  exact ⟨hDEAll, hDES7, hCF, schedT, fT, schedS, fS, hrunT, hdoneT, hrunS, hdoneS,
    h00, (hAgree _ (hObsOut 0 0)).symm.trans h00,
    h07, (hAgree _ (hObsOut 0 7)).symm.trans h07,
    h10, (hAgree _ (hObsOut 1 0)).symm.trans h10,
    h13, (hAgree _ (hObsOut 1 3)).symm.trans h13,
    hs0, (hAgree _ (hObsSent 0)).symm.trans hs0,
    hs1, (hAgree _ (hObsSent 1)).symm.trans hs1⟩

/-! ## 2. Three-rank asymmetric Triton-distributed ≡ TileScale witness (`W = 3, M = 2, H = 2`) -/

def threeRankParamsD1 : D1Params := ⟨3, 2, 2, threeRankCounts⟩

theorem threeRankParamsD1_cap : threeRankParamsD1.FitsCapacity := by
  intro s d; fin_cases s <;> fin_cases d <;> decide

noncomputable def sharedThreeRankInit : DistState :=
  { (DistState.single default) with
    numRanks := 3
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      | .global 0, { name := "send_buf" }, 0 => .of .bf16 (some 11)
      | .global 0, { name := "send_buf" }, 1 => .of .bf16 (some 13)
      | .global 0, { name := "send_buf" }, 2 => .of .bf16 (some 17)
      | .global 0, { name := "send_buf" }, 3 => .of .bf16 (some 19)
      | .global 0, { name := "send_buf" }, 4 => .of .bf16 (some 23)
      | .global 0, { name := "send_buf" }, 5 => .of .bf16 (some 29)
      | .global 1, { name := "send_buf" }, 0 => .of .bf16 (some 31)
      | .global 1, { name := "send_buf" }, 1 => .of .bf16 (some 37)
      | .global 1, { name := "send_buf" }, 2 => .of .bf16 (some 41)
      | .global 1, { name := "send_buf" }, 3 => .of .bf16 (some 43)
      | .global 1, { name := "send_buf" }, 4 => .of .bf16 (some 47)
      | .global 1, { name := "send_buf" }, 5 => .of .bf16 (some 53)
      | .global 2, { name := "send_buf" }, 0 => .of .bf16 (some 59)
      | .global 2, { name := "send_buf" }, 1 => .of .bf16 (some 61)
      | .global 2, { name := "send_buf" }, 2 => .of .bf16 (some 67)
      | .global 2, { name := "send_buf" }, 3 => .of .bf16 (some 71)
      | .global 2, { name := "send_buf" }, 4 => .of .bf16 (some 73)
      | .global 2, { name := "send_buf" }, 5 => .of .bf16 (some 79)
      | .global _, { name := "sync_flags" }, _ => .of .nat 0
      | .global _, { name := "done_flags" }, _ => .of .nat 0
      | .global _, { name := "D1.mid.stream" }, 0 => .of .nat 0
      | .global 2, { name := "sentinel" }, 0 => .of .bf16 (some 103)
      | _, _, _ => .of .bf16 (some 0) }

theorem sharedThreeRankInit_shared : SharedInit 3 sharedThreeRankInit := by
  constructor
  · intro r; fin_cases r <;> rfl
  · intro d s; fin_cases d <;> fin_cases s <;> exact ⟨rfl, rfl⟩

/-- Concrete 3-rank asymmetric equivalence witness (`W = 3, M = 2, H = 2`,
splits `[[1, 2, 0], [0, 1, 2], [2, 0, 1]]`) across all 3 ranks. -/
theorem threeRank_triton_tilescale_equiv
    (hOrder : ∀ r : Fin 3,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let lT := SingleCallLaunch threeRankParamsD1 Examples.writes
    let lS := launch (toTSParams threeRankParamsD1) Examples.writes
    DistEquiv lT lS sharedThreeRankInit observeAllObservable ∧
    DistEquiv lT lS sharedThreeRankInit (observeS7Tensors threeRankParamsD1) ∧
    DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
      ⟨threeRankParamsD1, Examples.writes⟩
      ⟨threeRankParamsD1, defaultSyncConfig, Examples.writes⟩ sharedThreeRankInit ∧
    ∃ schedT fT schedS fS,
      Run lT (lT.initial sharedThreeRankInit) schedT fT ∧ Complete fT ∧
      Run lS (lS.initial sharedThreeRankInit) schedS fS ∧ Complete fS ∧
      fT.mem.cell ⟨.global 0, "output", 5⟩ = .of .bf16 (some 71) ∧
      fS.mem.cell ⟨.global 0, "output", 5⟩ = .of .bf16 (some 71) ∧
      fT.mem.cell ⟨.global 1, "output", 5⟩ = .of .bf16 (some 37) ∧
      fS.mem.cell ⟨.global 1, "output", 5⟩ = .of .bf16 (some 37) ∧
      fT.mem.cell ⟨.global 2, "output", 5⟩ = .of .bf16 (some 79) ∧
      fS.mem.cell ⟨.global 2, "output", 5⟩ = .of .bf16 (some 79) ∧
      fT.mem.cell ⟨.global 2, "sentinel", 0⟩ = .of .bf16 (some 103) ∧
      fS.mem.cell ⟨.global 2, "sentinel", 0⟩ = .of .bf16 (some 103) := by
  obtain ⟨_, _, _, _, hCompT, hCompS, hImplT, _, hDEAll, _, _, hDES7, hCF⟩ :=
    triton_tilescale_all_to_all_equiv_bundle threeRankParamsD1 threeRankParamsD1_cap (by decide)
      Examples.writes sharedThreeRankInit sharedThreeRankInit_shared hOrder
  obtain ⟨schedT, fT, hrunT, hdoneT, _⟩ := hCompT
  obtain ⟨schedS, fS, hrunS, hdoneS, _⟩ := hCompS
  have hAgree := (triton_tilescale_all_to_all_cell_equiv threeRankParamsD1 threeRankParamsD1_cap
    (by decide) Examples.writes sharedThreeRankInit sharedThreeRankInit_shared hOrder
    hrunT hdoneT hrunS hdoneS).1
  obtain ⟨_, _, hOutT, _, hFrameT⟩ := hImplT.2 schedT fT hrunT hdoneT
  have h05 : fT.mem.cell ⟨.global 0, "output", 5⟩ = .of .bf16 (some 71) := by
    simpa [threeRankParamsD1, threeRankCounts,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr, sharedThreeRankInit]
      using hOutT ⟨2, by decide⟩ ⟨0, by decide⟩ 1 (by decide) ⟨1, by decide⟩
  have h15 : fT.mem.cell ⟨.global 1, "output", 5⟩ = .of .bf16 (some 37) := by
    simpa [threeRankParamsD1, threeRankCounts,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr, sharedThreeRankInit]
      using hOutT ⟨1, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  have h25 : fT.mem.cell ⟨.global 2, "output", 5⟩ = .of .bf16 (some 79) := by
    simpa [threeRankParamsD1, threeRankCounts,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.sendOffset,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.prefixSum,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr,
      VeriTile.Bench.MoeAllToAllSingle2D.Layout.sendAddr, sharedThreeRankInit]
      using hOutT ⟨2, by decide⟩ ⟨2, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  have hs2 : fT.mem.cell ⟨.global 2, "sentinel", 0⟩ = .of .bf16 (some 103) := by
    have hf := hFrameT ⟨.global 2, "sentinel", 0⟩
      (fun _ _ _ _ h => by have := congrArg Addr.region h; simp [VeriTile.Bench.MoeAllToAllSingle2D.Layout.Params.recvCell, VeriTile.Bench.MoeAllToAllSingle2D.Layout.recvAddr] at this)
      (fun _ _ _ _ _ _ h => by have := congrArg Addr.region h; simp [VeriTile.Bench.MoeAllToAllSingle2D.Layout.outAddr] at this)
      (fun _ h => by have := congrArg Addr.region h; simp [HostBarrier.midMarker] at this)
    simpa [sharedThreeRankInit] using hf
  have hObsOut : ∀ r off, IsObservableAddr ⟨.global r, "output", off⟩ := fun _ _ h => by
    rcases h with h | h | h <;> simp at h
  have hObsSent : IsObservableAddr ⟨.global 2, "sentinel", 0⟩ := fun h => by
    rcases h with h | h | h <;> simp at h
  exact ⟨hDEAll, hDES7, hCF, schedT, fT, schedS, fS, hrunT, hdoneT, hrunS, hdoneS,
    h05, (hAgree _ (hObsOut 0 5)).symm.trans h05,
    h15, (hAgree _ (hObsOut 1 5)).symm.trans h15,
    h25, (hAgree _ (hObsOut 2 5)).symm.trans h25,
    hs2, (hAgree _ hObsSent).symm.trans hs2⟩

/-! ## 3. Concrete negative control witnesses -/

/-- Concrete wait-removed TileScale negative control against Triton-distributed D1. -/
theorem negative_wait_removed_witness
    (hOrder : ∀ r : Fin 2,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let lT := SingleCallLaunch negParamsD1 Examples.writes
    let lBad := noWaitLaunch negParams Examples.writes
    ¬ DistEquiv lT lBad sharedNegInit observeAllObservable ∧
    ¬ DistEquiv lT lBad sharedNegInit (observeSharedCells negParamsD1) ∧
    ¬ DistEquiv lT lBad sharedNegInit (observeCoveredOutput negParamsD1) ∧
    ¬ DistEquiv lT lBad sharedNegInit (observeS7Tensors negParamsD1) ∧
    ¬ DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
      ⟨negParamsD1, Examples.writes⟩ ⟨negParamsD1, noWaitSyncConfig, Examples.writes⟩
      sharedNegInit :=
  triton_not_equiv_tilescale_noWait Examples.writes hOrder

/-- Concrete misrouted TileScale negative control against Triton-distributed D1. -/
theorem negative_misrouted_witness
    (hOrder : ∀ r : Fin 2,
      Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let lT := SingleCallLaunch twoRankParamsD1 Examples.writes
    let lMis := launch (toTSParams misroutedParamsD1) Examples.writes
    Safe lT sharedTwoRankInit ∧ Safe lMis sharedTwoRankInit ∧
    Completes lT sharedTwoRankInit ∧ Completes lMis sharedTwoRankInit ∧
    ¬ DistEquiv lT lMis sharedTwoRankInit
        (fun mem => (mem ⟨.global 1, "output", 0⟩).readAs .bf16) ∧
    ¬ DistEquiv lT lMis sharedTwoRankInit observeAllObservable ∧
    ¬ DistEquiv lT lMis sharedTwoRankInit (observeS7Tensors twoRankParamsD1) ∧
    ¬ DistCrossFrontendEquiv tritonDistA2AProjection tileScaleA2AProjection
        ⟨twoRankParamsD1, Examples.writes⟩
        ⟨misroutedParamsD1, defaultSyncConfig, Examples.writes⟩ sharedTwoRankInit :=
  triton_not_equiv_misrouted_tilescale Examples.writes hOrder

/-! ## 4. Axiom and trust-assumption audits -/

#axiomsClean twoRank_triton_tilescale_equiv
#axiomsClean threeRank_triton_tilescale_equiv
#axiomsClean negative_wait_removed_witness
#axiomsClean negative_misrouted_witness

/--
info: Trust assumptions used by twoRank_triton_tilescale_equiv:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in #print_trust_assumptions twoRank_triton_tilescale_equiv

/--
info: Trust assumptions used by threeRank_triton_tilescale_equiv:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in #print_trust_assumptions threeRank_triton_tilescale_equiv

/--
info: Trust assumptions used by negative_wait_removed_witness:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in #print_trust_assumptions negative_wait_removed_witness

/--
info: Trust assumptions used by negative_misrouted_witness:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in #print_trust_assumptions negative_misrouted_witness

end VeriTile.Bench.Equiv.MoeAllToAll.Check
