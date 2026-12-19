import bench.tilelang.moe.all_to_all_single_2d_proof.Correct
import Mathlib.Tactic.FinCases

/-! Concrete zero-binder positive and negative witnesses for TileScale
`all_to_all_single_2d` (K-M.15, `#194`). Zero `open private`, zero staging imports,
`#print_trust_assumptions: none`.

1. `twoRank_positive_check`: 2-rank asymmetric geometry (`W = 2, M = 3, H = 2`,
   splits `[[1, 2], [3, 0]]`, distinct nonzero BF16 payloads) exercising
   `tilescale_all_to_all_single_2d_correct`, exact S7 outputs across all 6 rows,
   step bound `≤ 232`, completed flags, and exterior sentinels.
2. `threeRank_asymmetric_check`: 3-rank asymmetric geometry (`W = 3, M = 2, H = 2`,
   splits `[[1, 2, 0], [0, 1, 2], [2, 0, 1]]`, covering self-routes, empty routes,
   and multi-row cross-rank routes across all 3 ranks), proving `Safe`, `Completes`,
   `ImplementsAll`, step bound `≤ 378`, exact BF16 outputs across all 3 ranks, and
   sentinel preservation.
3. `wait_removed_negative_check`: zero-binder witness that removing `T.wait_eq`
   breaks `DRF`, `Safe`, `ImplementsAll` (both `Post` and standalone S7 `AllToAllV`),
   produces concrete stale output `0 ≠ 17`, and breaks `DistEquiv` vs `launch`.
4. `gpu_scope_negative_check`: zero-binder witness that weakening `scope="sys"` to
   `scope="gpu"` breaks `DRF`, `Safe`, and `ImplementsAll`. -/

namespace VeriTile.Bench.TileScaleAllToAllSingle2DProof.Check
open VeriTile.Dist VeriTile.Dist.Protocol VeriTile.Equiv
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleAllToAllSingle2D
open VeriTile.Bench.TileScaleAllToAllSingle2DProof

/-! ## 1. Two-rank asymmetric concrete witness (`W = 2, M = 3, H = 2`) -/

private theorem sentinel0_untouched :
    ¬ IsTouched twoRankParams ⟨.global 0, "sentinel", 0⟩ := by
  rintro (⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩) <;>
    (have := congrArg Addr.region h; simp [Params.recvCell, recvAddr,
      Params.outCell, outAddr, syncFlagAddr, doneFlagAddr] at this)

private theorem sentinel1_untouched :
    ¬ IsTouched twoRankParams ⟨.global 1, "sentinel", 0⟩ := by
  rintro (⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩) <;>
    (have := congrArg Addr.region h; simp [Params.recvCell, recvAddr,
      Params.outCell, outAddr, syncFlagAddr, doneFlagAddr] at this)

/-- Zero-binder two-rank asymmetric witness for `tilescale_all_to_all_single_2d_correct`. -/
theorem twoRank_positive_check :
    let l := launch twoRankParams Examples.writes
    Safe l twoRankInit ∧
    CanCompleteFromEveryPrefix l twoRankInit ∧
    Completes l twoRankInit ∧
    ImplementsAll l twoRankInit (Post twoRankParams twoRankInit) ∧
    (∀ sched f, Run l (l.initial twoRankInit) sched f → sched.length ≤ 232) ∧
    ∃ sched final, Run l (l.initial twoRankInit) sched final ∧
      Complete final ∧
      ¬ DataRace l final.history ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (0, ⟨0, by decide⟩) = 11 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (1, ⟨0, by decide⟩) = 31 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨0, by decide⟩ (3, ⟨1, by decide⟩) = 53 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 17 ∧
      tensor (W := 2) (H := 2) final.mem "output" ⟨1, by decide⟩ (1, ⟨1, by decide⟩) = 29 ∧
      final.mem.cell ⟨.global 0, "sentinel", 0⟩ = .of .bf16 (some 97) ∧
      final.mem.cell ⟨.global 1, "sentinel", 0⟩ = .of .bf16 (some 101) := by
  obtain ⟨_, hSafe, _, _, _, hEvery, hComp, hImpl, hBound⟩ :=
    tilescale_all_to_all_single_2d_correct twoRankParams twoRankParams_cap (by decide)
      Examples.writes twoRankInit twoRankInit_fresh
  obtain ⟨sched, final, hrun, hdone, hnoRace⟩ := hComp
  obtain ⟨_, hS7, _, _, _, hFrame⟩ := hImpl.2 sched final hrun hdone
  refine ⟨hSafe, hEvery, ⟨sched, final, hrun, hdone, hnoRace⟩, hImpl,
    fun s f r => by simpa [twoRankParams] using hBound s f r,
    sched, final, hrun, hdone, hnoRace, ?_, ?_, ?_, ?_, ?_,
    by simpa [twoRankInit] using hFrame _ sentinel0_untouched,
    by simpa [twoRankInit] using hFrame _ sentinel1_untouched⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨0, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨1, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨1, by decide⟩ ⟨0, by decide⟩ 2 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      twoRankParams, twoRankCounts, tensor, twoRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨0, by decide⟩ ⟨1, by decide⟩ 1 (by decide) ⟨1, by decide⟩

/-! ## 2. Three-rank asymmetric concrete witness (`W = 3, M = 2, H = 2`) -/

/-- Asymmetric 3-rank split matrix `[[1, 2, 0], [0, 1, 2], [2, 0, 1]]`:
covers self-routes, empty routes, and multi-row cross-rank routes across all 3 ranks. -/
def threeRankCounts : Fin 3 → Fin 3 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨0, _⟩, ⟨2, _⟩ => 0
  | ⟨1, _⟩, ⟨0, _⟩ => 0
  | ⟨1, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨2, _⟩ => 2
  | ⟨2, _⟩, ⟨0, _⟩ => 2
  | ⟨2, _⟩, ⟨1, _⟩ => 0
  | ⟨2, _⟩, ⟨2, _⟩ => 1

def threeRankParams : Params := ⟨3, 2, 2, threeRankCounts⟩

theorem threeRankParams_cap : threeRankParams.FitsCapacity := by
  intro s d; fin_cases s <;> fin_cases d <;> decide

/-- Initial distributed state for the 3-rank asymmetric witness with distinct
nonzero BF16-representable payloads across all 3 ranks and exterior sentinels. -/
noncomputable def threeRankInit : DistState :=
  { (DistState.single default) with
    numRanks := 3
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      -- Rank 0 sends: row 0 -> r0 ([11, 13]), rows 1..2 -> r1 ([17, 19], [23, 29])
      | .global 0, { name := "send_buf" }, 0 => .of .bf16 (some 11)
      | .global 0, { name := "send_buf" }, 1 => .of .bf16 (some 13)
      | .global 0, { name := "send_buf" }, 2 => .of .bf16 (some 17)
      | .global 0, { name := "send_buf" }, 3 => .of .bf16 (some 19)
      | .global 0, { name := "send_buf" }, 4 => .of .bf16 (some 23)
      | .global 0, { name := "send_buf" }, 5 => .of .bf16 (some 29)
      -- Rank 1 sends: row 0 -> r1 ([31, 37]), rows 1..2 -> r2 ([41, 43], [47, 53])
      | .global 1, { name := "send_buf" }, 0 => .of .bf16 (some 31)
      | .global 1, { name := "send_buf" }, 1 => .of .bf16 (some 37)
      | .global 1, { name := "send_buf" }, 2 => .of .bf16 (some 41)
      | .global 1, { name := "send_buf" }, 3 => .of .bf16 (some 43)
      | .global 1, { name := "send_buf" }, 4 => .of .bf16 (some 47)
      | .global 1, { name := "send_buf" }, 5 => .of .bf16 (some 53)
      -- Rank 2 sends: rows 0..1 -> r0 ([59, 61], [67, 71]), row 2 -> r2 ([73, 79])
      | .global 2, { name := "send_buf" }, 0 => .of .bf16 (some 59)
      | .global 2, { name := "send_buf" }, 1 => .of .bf16 (some 61)
      | .global 2, { name := "send_buf" }, 2 => .of .bf16 (some 67)
      | .global 2, { name := "send_buf" }, 3 => .of .bf16 (some 71)
      | .global 2, { name := "send_buf" }, 4 => .of .bf16 (some 73)
      | .global 2, { name := "send_buf" }, 5 => .of .bf16 (some 79)
      | .global _, { name := "sync_flags" }, _ => .of .nat 0
      | .global _, { name := "done_flags" }, _ => .of .nat 0
      | .global 2, { name := "sentinel" }, 0 => .of .bf16 (some 103)
      | _, _, _ => .of .bf16 (some 0) }

theorem threeRankInit_fresh : FreshFlags 3 threeRankInit := by
  intro d s; fin_cases d <;> fin_cases s <;> exact ⟨rfl, rfl⟩

private theorem threeRank_sentinel2_untouched :
    ¬ IsTouched threeRankParams ⟨.global 2, "sentinel", 0⟩ := by
  rintro (⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩) <;>
    (have := congrArg Addr.region h; simp [Params.recvCell, recvAddr,
      Params.outCell, outAddr, syncFlagAddr, doneFlagAddr] at this)

/-- Zero-binder 3-rank asymmetric witness exercising `tilescale_all_to_all_single_2d_correct`,
step bound `≤ 378`, exact post-exchange BF16 outputs across all 3 ranks, and sentinel frame. -/
theorem threeRank_asymmetric_check :
    let l := launch threeRankParams Examples.writes
    Safe l threeRankInit ∧
    CanCompleteFromEveryPrefix l threeRankInit ∧
    Completes l threeRankInit ∧
    ImplementsAll l threeRankInit (Post threeRankParams threeRankInit) ∧
    (∀ sched f, Run l (l.initial threeRankInit) sched f → sched.length ≤ 378) ∧
    ∃ sched final, Run l (l.initial threeRankInit) sched final ∧
      Complete final ∧
      ¬ DataRace l final.history ∧
      -- Rank 0 receives row 0 from r0 ([11, 13]) and rows 1..2 from r2 ([59, 61], [67, 71])
      tensor (W := 3) (H := 2) final.mem "output" ⟨0, by decide⟩ (0, ⟨0, by decide⟩) = 11 ∧
      tensor (W := 3) (H := 2) final.mem "output" ⟨0, by decide⟩ (2, ⟨1, by decide⟩) = 71 ∧
      -- Rank 1 receives rows 0..1 from r0 ([17, 19], [23, 29]) and row 2 from r1 ([31, 37])
      tensor (W := 3) (H := 2) final.mem "output" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 17 ∧
      tensor (W := 3) (H := 2) final.mem "output" ⟨1, by decide⟩ (2, ⟨1, by decide⟩) = 37 ∧
      -- Rank 2 receives rows 0..1 from r1 ([41, 43], [47, 53]) and row 2 from r2 ([73, 79])
      tensor (W := 3) (H := 2) final.mem "output" ⟨2, by decide⟩ (0, ⟨0, by decide⟩) = 41 ∧
      tensor (W := 3) (H := 2) final.mem "output" ⟨2, by decide⟩ (2, ⟨1, by decide⟩) = 79 ∧
      final.mem.cell ⟨.global 2, "sentinel", 0⟩ = .of .bf16 (some 103) := by
  obtain ⟨_, hSafe, _, _, _, hEvery, hComp, hImpl, hBound⟩ :=
    tilescale_all_to_all_single_2d_correct threeRankParams threeRankParams_cap (by decide)
      Examples.writes threeRankInit threeRankInit_fresh
  obtain ⟨sched, final, hrun, hdone, hnoRace⟩ := hComp
  obtain ⟨_, hS7, _, _, _, hFrame⟩ := hImpl.2 sched final hrun hdone
  refine ⟨hSafe, hEvery, ⟨sched, final, hrun, hdone, hnoRace⟩, hImpl,
    fun s f r => by simpa [threeRankParams] using hBound s f r,
    sched, final, hrun, hdone, hnoRace, ?_, ?_, ?_, ?_, ?_, ?_,
    by simpa [threeRankInit] using hFrame _ threeRank_sentinel2_untouched⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      threeRankParams, threeRankCounts, tensor, threeRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨0, by decide⟩ ⟨0, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      threeRankParams, threeRankCounts, tensor, threeRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨2, by decide⟩ ⟨0, by decide⟩ 1 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      threeRankParams, threeRankCounts, tensor, threeRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      threeRankParams, threeRankCounts, tensor, threeRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨1, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      threeRankParams, threeRankCounts, tensor, threeRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨1, by decide⟩ ⟨2, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      threeRankParams, threeRankCounts, tensor, threeRankInit, MemCell.readAs, MemCell.of]
      using hS7 ⟨2, by decide⟩ ⟨2, by decide⟩ 0 (by decide) ⟨1, by decide⟩

/-! ## 3. Concrete zero-binder negative witnesses -/

/-- Zero-binder wait-removed negative control witness. -/
theorem wait_removed_negative_check :
    let l := launch negParams Examples.writes
    let lBad := noWaitLaunch negParams Examples.writes
    SoundLaunch lBad ∧
    (∃ sched final, Run lBad (lBad.initial negInit) sched final ∧
      Complete final ∧
      DataRace lBad final.history ∧
      tensor (W := 2) (H := 1) final.mem "output" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 0 ∧
      tensor (W := 2) (H := 1) negInit "send_buf" ⟨0, by decide⟩ (1, ⟨0, by decide⟩) = 17 ∧
      ¬ AllToAllV negParams.compactLayout
          (tensor (W := 2) (H := 1) negInit "send_buf")
          (tensor (W := 2) (H := 1) final.mem "output")) ∧
    ¬ DRF lBad negInit ∧
    ¬ Safe lBad negInit ∧
    ¬ ImplementsAll lBad negInit (Post negParams negInit) ∧
    ¬ ImplementsAll lBad negInit
        (fun f => AllToAllV negParams.compactLayout
          (tensor (W := 2) (H := 1) negInit "send_buf")
          (tensor (W := 2) (H := 1) f.mem "output")) ∧
    ¬ DistEquiv l lBad negInit
        (fun mem => (mem ⟨.global 1, "output", 0⟩).readAs .bf16) :=
  wait_removed_fails_all Examples.writes

/-- Zero-binder `gpu`-scope negative control witness. -/
theorem gpu_scope_negative_check :
    let lGpu := gpuScopeLaunch negParams Examples.writes
    SoundLaunch lGpu ∧
    (∃ sched final, Run lGpu (lGpu.initial negInit) sched final ∧
      Complete final ∧
      DataRace lGpu final.history) ∧
    ¬ DRF lGpu negInit ∧
    ¬ Safe lGpu negInit ∧
    ¬ ImplementsAll lGpu negInit (Post negParams negInit) :=
  gpu_scope_fails_drf_and_implementsAll Examples.writes

/-! ## 4. Axiom and trust-assumption audits -/

#axiomsClean twoRank_positive_check
#axiomsClean threeRank_asymmetric_check
#axiomsClean wait_removed_negative_check
#axiomsClean gpu_scope_negative_check

/--
info: Trust assumptions used by twoRank_positive_check:
  none
-/
#guard_msgs in #print_trust_assumptions twoRank_positive_check

/--
info: Trust assumptions used by threeRank_asymmetric_check:
  none
-/
#guard_msgs in #print_trust_assumptions threeRank_asymmetric_check

/--
info: Trust assumptions used by wait_removed_negative_check:
  none
-/
#guard_msgs in #print_trust_assumptions wait_removed_negative_check

/--
info: Trust assumptions used by gpu_scope_negative_check:
  none
-/
#guard_msgs in #print_trust_assumptions gpu_scope_negative_check

end VeriTile.Bench.TileScaleAllToAllSingle2DProof.Check
