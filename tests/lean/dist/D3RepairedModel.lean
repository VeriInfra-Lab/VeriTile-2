import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedModel
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.OriginalRace
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D3 (`all_to_all_vdev_2d_offset_inter_node`) Repaired Model, P8, and P6 (`#185`)

Exercises only public exports (zero `open private`) of `Proofs/RepairedModel.lean` and
`Proofs/OriginalRace.lean` on the abstract event-level D3 model (no source connection):

1. **P5 — Repaired multi-node model on an asymmetric 2-node × 2-local-rank fixture (`sampleParams`,
   `H = 2`, `maxNumToken = 4`):**
   - `d3_repaired_sound`: unconditional 7-field `SoundLaunch` (including M2 `RosterDiscipline`).
   - `d3_repaired_drf`, `d3_repaired_safe`: all-schedules `DRF` (zero `CountingEdge`s) and `Safe`.
   - `d3_repaired_completes_and_liveness`: `Completes` and `CanCompleteFromEveryPrefix`.
   - `d3_repaired_implements_all`: `ImplementsAll` against `Postcondition` (including signed S7
     `AllToAllV sampleParams.compactLayout` and exterior framing).
   - `d3_repaired_concrete_readback`: concrete nonzero BF16 `outputTensor` readbacks covering all
     four routing classes (self-route `0 → 0`, same-node cross-rank `0 → 1`, cross-node same-local
     `0 → 2`, and cross-node relay-pull `0 → 3` via relay `2` and `1 → 2` via relay `3`), plus
     exterior sentinel preservation (`sentinelAddr = 97`).

2. **P8 — Event-level metadata agreement (`CountsAgree` / `OffsetsAgree`) inside the P5 model:**
   - `d3_p8_after_meta_wait`: post-L236 wait agreement on `recv_splits` and `recv_offsets`.
   - `d3_p8_after_compute_out_meta`: post-Phase 3 `computeOutMetaSeg` agreement on all four tables.
   - `d3_p8_concrete_counts_and_offsets`: `CountsAgree ∧ OffsetsAgree` at completion with concrete
     numerical checks on asymmetric `per_node_offsets` and `out_offsets` prefix sums.

3. **P6 — Negative controls on the exact same parameterized `d3Launch`:**
   - `d3_p6_no_quiet_stale_inflight_fault`: missing `quiet` before `signal_op` (`withQuiet = false`)
     reaches an `InFlight` stale relay cell (`bf16Cell 7 ≠ bf16Cell 9`) and `Fault` (`¬ Safe`).
   - `d3_p6_no_quiet_race_and_not_drf`: explicit signed `DataRace`, `¬ DRF`, and `¬ ImplementsAll`.
   - `d3_p6_plain_wait_race_and_not_drf`: plain `.atomic .sys .acquire` wait at L236
     (`shmemWaits = false`, A3/W1 conflict) yields explicit `DataRace`, `¬ DRF`, and
     `¬ ImplementsAll`.
   - `d3_p6_repaired_same_fixture_passes`: on the exact same `negParams` and `negInit`, enabling
     both repairs (`repairedLaunch`) restores `Safe`, `DRF`, `Completes`,
     `CanCompleteFromEveryPrefix`, `ImplementsAll`, and exact `bf16Cell 9` delivery. -/

namespace VeriTile.Tests.Dist.D3RepairedModel

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeAllToAllInterNode.RepairedModel
open VeriTile.Bench.MoeAllToAllInterNode.OriginalRace
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ## 1. Concrete asymmetric 2-node × 2-local-rank fixture (`H = 2`, `maxNumToken = 4`) -/

/-- Asymmetric 4×4 token split matrix exercising zero routes, self-routes, same-node cross-rank
routes, cross-node same-local-rank routes, and cross-node cross-local-rank relay-pull routes. -/
def sampleCount : Fin 4 → Fin 4 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨0, _⟩, ⟨2, _⟩ => 1
  | ⟨0, _⟩, ⟨3, _⟩ => 2
  | ⟨1, _⟩, ⟨0, _⟩ => 0
  | ⟨1, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨2, _⟩ => 3
  | ⟨1, _⟩, ⟨3, _⟩ => 1
  | ⟨2, _⟩, ⟨0, _⟩ => 2
  | ⟨2, _⟩, ⟨1, _⟩ => 1
  | ⟨2, _⟩, ⟨2, _⟩ => 1
  | ⟨2, _⟩, ⟨3, _⟩ => 0
  | ⟨3, _⟩, ⟨0, _⟩ => 1
  | ⟨3, _⟩, ⟨1, _⟩ => 0
  | ⟨3, _⟩, ⟨2, _⟩ => 2
  | ⟨3, _⟩, ⟨3, _⟩ => 0

def sampleParams : Params where
  H := 2
  maxNumToken := 4
  count := sampleCount

theorem sampleParams_fits : sampleParams.FitsRelay := by
  intro s tn
  fin_cases s <;> fin_cases tn <;> decide

/-- Exterior address outside every D3 buffer (used to check memory framing). -/
def sentinelAddr : Addr := ⟨.global 1, "sentinel", 0⟩

theorem sentinelAddr_not_written : ¬ WrittenCell sampleParams sentinelAddr := by
  intro h
  rcases h with ⟨r, d, h1 | h1 | h1 | h1 | h1 | h1⟩ | ⟨d, s, k, h1⟩ | ⟨rel, sn, h1⟩ | ⟨s, d, k, _, h1 | h1⟩ <;>
    (have hr := congrArg Addr.region h1
     simp [sentinelAddr, perNodeOffCell, inOffCell, recvSplitsCell, recvOffsetsCell,
       outSplitsCell, outOffCell, metaSigCell, relaySigCell,
       Params.relayDataCell, relayCell, Params.outputDataCell, outputCell] at hr)

/-- Concrete initial `DistState` for `sampleParams`:
- `in_splits[s][d] = sampleCount s d`, all signals `0`;
- distinct nonzero BF16 payloads across self-route, same-node, cross-node direct, and cross-node
  relay-pull paths;
- stale sentinels (`7`) in `transfer_buffer` and `output`;
- exterior sentinel `97` at `sentinelAddr`. -/
noncomputable def sampleInit : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun q =>
      match q.space, q.region, q.offset with
      | .global 0, { name := "in_splits" }, off =>
          if h : off < 4 then .of .nat (sampleCount 0 ⟨off, h⟩) else .of .nat 0
      | .global 1, { name := "in_splits" }, off =>
          if h : off < 4 then .of .nat (sampleCount 1 ⟨off, h⟩) else .of .nat 0
      | .global 2, { name := "in_splits" }, off =>
          if h : off < 4 then .of .nat (sampleCount 2 ⟨off, h⟩) else .of .nat 0
      | .global 3, { name := "in_splits" }, off =>
          if h : off < 4 then .of .nat (sampleCount 3 ⟨off, h⟩) else .of .nat 0
      | .global _, { name := "meta_signal" }, _ => .of .nat 0
      | .global _, { name := "relay_signal" }, _ => .of .nat 0
      -- Rank 0 input rows (sendOffsets: d=0 -> 0, d=1 -> 1, d=2 -> 3, d=3 -> 4; H = 2):
      --   0 -> 0 row 0 (self-route): [11, 13]
      | .global 0, { name := "input" }, 0 => .of .bf16 (some 11)
      | .global 0, { name := "input" }, 1 => .of .bf16 (some 13)
      --   0 -> 1 row 1 (same-node cross-rank): [17, 19]
      | .global 0, { name := "input" }, 4 => .of .bf16 (some 17)
      | .global 0, { name := "input" }, 5 => .of .bf16 (some 19)
      --   0 -> 2 row 0 (cross-node same-local-rank): [23, 29]
      | .global 0, { name := "input" }, 6 => .of .bf16 (some 23)
      | .global 0, { name := "input" }, 7 => .of .bf16 (some 29)
      --   0 -> 3 row 1 (cross-node cross-local-rank via relay 2): [31, 37]
      | .global 0, { name := "input" }, 10 => .of .bf16 (some 31)
      | .global 0, { name := "input" }, 11 => .of .bf16 (some 37)
      -- Rank 1 input rows (sendOffsets: d=0 -> 0, d=1 -> 0, d=2 -> 1, d=3 -> 4; H = 2):
      --   1 -> 2 row 2 (cross-node cross-local-rank via relay 3): [41, 43]
      | .global 1, { name := "input" }, 6 => .of .bf16 (some 41)
      | .global 1, { name := "input" }, 7 => .of .bf16 (some 43)
      -- Rank 3 input rows (sendOffsets: d=0 -> 0, d=1 -> 1, d=2 -> 1, d=3 -> 3; H = 2):
      --   3 -> 0 row 0 (cross-node cross-local-rank via relay 1): [53, 59]
      | .global 3, { name := "input" }, 0 => .of .bf16 (some 53)
      | .global 3, { name := "input" }, 1 => .of .bf16 (some 59)
      -- Exterior sentinel cell
      | .global 1, { name := "sentinel" }, 0 => .of .bf16 (some 97)
      -- Nonzero stale sentinel on all other cells (including transfer_buffer and output)
      | _, _, _ => .of .bf16 (some 7) }

theorem sampleInit_valid : ValidInit sampleParams sampleInit := by
  refine ⟨?_, ?_, ?_⟩
  · intro s d
    fin_cases s <;> fin_cases d <;> rfl
  · intro d s k
    fin_cases d <;> fin_cases s <;> fin_cases k <;> rfl
  · intro rel sn
    fin_cases rel <;> fin_cases sn <;> rfl

/-! ## 2. P5 — Repaired multi-node model instantiations -/

theorem d3_repaired_sound :
    SoundLaunch (repairedLaunch sampleParams putCellWrites) :=
  repaired_sound sampleParams putCellWrites

theorem d3_repaired_drf :
    DRF (repairedLaunch sampleParams putCellWrites) sampleInit :=
  repaired_drf sampleParams putCellWrites sampleParams_fits sampleInit_valid

theorem d3_repaired_safe :
    Safe (repairedLaunch sampleParams putCellWrites) sampleInit :=
  repaired_safe sampleParams putCellWrites sampleParams_fits sampleInit_valid

theorem d3_repaired_completes_and_liveness :
    Completes (repairedLaunch sampleParams putCellWrites) sampleInit ∧
    CanCompleteFromEveryPrefix (repairedLaunch sampleParams putCellWrites) sampleInit :=
  ⟨repaired_completes sampleParams putCellWrites sampleParams_fits sampleInit_valid,
   repaired_can_complete_from_every_prefix sampleParams putCellWrites sampleParams_fits sampleInit_valid⟩

theorem d3_repaired_implements_all :
    ImplementsAll (repairedLaunch sampleParams putCellWrites) sampleInit
      (Postcondition sampleParams sampleInit) :=
  repaired_implements_all sampleParams putCellWrites sampleParams_fits sampleInit_valid

/-- Concrete readback on every completed run of `repairedLaunch sampleParams putCellWrites`:
signed S7 `AllToAllV`, concrete nonzero BF16 values across all four routing classes (self-route,
same-node cross-rank, cross-node direct, cross-node relay-pull), and exterior sentinel framing. -/
theorem d3_repaired_concrete_readback
    {sched : Schedule} {final : Config Nat}
    (hrun : Run (repairedLaunch sampleParams putCellWrites)
      ((repairedLaunch sampleParams putCellWrites).initial sampleInit) sched final)
    (hcomp : Complete final) :
    AllToAllV sampleParams.compactLayout (inputTensor sampleParams sampleInit)
      (outputTensor sampleParams final.mem) ∧
    -- 0 -> 0 row 0 (recvOffset 0 0 = 0): [11, 13]
    outputTensor sampleParams final.mem 0 (0, ⟨0, by decide⟩) = 11 ∧
    outputTensor sampleParams final.mem 0 (0, ⟨1, by decide⟩) = 13 ∧
    -- 0 -> 1 row 1 (recvOffset 1 0 = 0, row 0 + 1 = 1): [17, 19]
    outputTensor sampleParams final.mem 1 (1, ⟨0, by decide⟩) = 17 ∧
    outputTensor sampleParams final.mem 1 (1, ⟨1, by decide⟩) = 19 ∧
    -- 0 -> 2 row 0 (recvOffset 2 0 = 0): [23, 29]
    outputTensor sampleParams final.mem 2 (0, ⟨0, by decide⟩) = 23 ∧
    outputTensor sampleParams final.mem 2 (0, ⟨1, by decide⟩) = 29 ∧
    -- 0 -> 3 row 1 (recvOffset 3 0 = 0, row 0 + 1 = 1, cross-node via relay 2): [31, 37]
    outputTensor sampleParams final.mem 3 (1, ⟨0, by decide⟩) = 31 ∧
    outputTensor sampleParams final.mem 3 (1, ⟨1, by decide⟩) = 37 ∧
    -- 1 -> 2 row 2 (recvOffset 2 1 = 1, row 1 + 2 = 3, cross-node via relay 3): [41, 43]
    outputTensor sampleParams final.mem 2 (3, ⟨0, by decide⟩) = 41 ∧
    outputTensor sampleParams final.mem 2 (3, ⟨1, by decide⟩) = 43 ∧
    -- 3 -> 0 row 0 (recvOffset 0 3 = 1 + 0 + 2 = 3, cross-node via relay 1): [53, 59]
    outputTensor sampleParams final.mem 0 (3, ⟨0, by decide⟩) = 53 ∧
    outputTensor sampleParams final.mem 0 (3, ⟨1, by decide⟩) = 59 ∧
    -- Exterior sentinel frame preserved
    final.mem.cell sentinelAddr = .of .bf16 (some 97) := by
  obtain ⟨_, _, _, ha2a, hframe⟩ :=
    repaired_post sampleParams putCellWrites sampleParams_fits sampleInit_valid hrun hcomp
  refine ⟨ha2a, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 0 0 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 0 0 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 0 1 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 0 1 1 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 0 2 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 0 2 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 0 3 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 0 3 1 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 1 2 2 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 1 2 2 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 3 0 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, sampleInit] using
      ha2a 3 0 0 (by decide) ⟨1, by decide⟩
  · rw [hframe sentinelAddr sentinelAddr_not_written]; rfl

/-! ## 3. P8 — Event-level `CountsAgree` & `OffsetsAgree` instantiations -/

theorem d3_p8_after_meta_wait
    {sched : Schedule} {f : Config Nat}
    (hrun : Run (repairedLaunch sampleParams putCellWrites)
      ((repairedLaunch sampleParams putCellWrites).initial sampleInit) sched f)
    (d : Fin 4)
    (hwaited : ∀ s : Fin 4, ∀ k : Fin 2,
      (metaCta d, .wait (.word (metaSigCell d s k)) .ge 1 (.shmem .acquire)) ∈ f.trace) :
    ∀ s : Fin 4,
      f.mem.cell (recvSplitsCell d s) = .of .nat (sampleParams.count s d) ∧
      f.mem.cell (recvOffsetsCell d s) = .of .nat (sampleParams.perNodeOffset s d) :=
  repaired_p8_after_meta_wait sampleParams putCellWrites sampleParams_fits sampleInit_valid hrun d hwaited

theorem d3_p8_after_compute_out_meta
    {sched : Schedule} {f : Config Nat}
    (hrun : Run (repairedLaunch sampleParams putCellWrites)
      ((repairedLaunch sampleParams putCellWrites).initial sampleInit) sched f)
    (d : Fin 4)
    (hseg : Occurrence.segment (metaCta d) (computeOutMetaReads d) (computeOutMetaWrites d) ∈ f.history) :
    ∀ s : Fin 4,
      f.mem.cell (recvSplitsCell d s) = .of .nat (sampleParams.count s d) ∧
      f.mem.cell (outSplitsCell d s) = .of .nat (sampleParams.count s d) ∧
      f.mem.cell (recvOffsetsCell d s) = .of .nat (sampleParams.perNodeOffset s d) ∧
      f.mem.cell (outOffCell d s) = .of .nat (sampleParams.recvOffset d s) :=
  repaired_p8_after_compute_out_meta sampleParams putCellWrites sampleParams_fits sampleInit_valid hrun d hseg

/-- Concrete P8 `CountsAgree` and `OffsetsAgree` at completion with explicit asymmetric metadata
readbacks (`recv_splits`, `out_splits`, `recv_offsets` = sender `per_node_offsets`, `out_offsets` =
exclusive prefix sums). -/
theorem d3_p8_concrete_counts_and_offsets
    {sched : Schedule} {final : Config Nat}
    (hrun : Run (repairedLaunch sampleParams putCellWrites)
      ((repairedLaunch sampleParams putCellWrites).initial sampleInit) sched final)
    (hcomp : Complete final) :
    CountsAgree sampleParams final.mem ∧
    OffsetsAgree sampleParams final.mem ∧
    final.mem.cell (recvSplitsCell 2 1) = .of .nat 3 ∧
    final.mem.cell (outSplitsCell 2 1) = .of .nat 3 ∧
    -- perNodeOffset 1 3 = count 1 2 = 3 (since rank 3 has localRank 1 on node 1)
    final.mem.cell (recvOffsetsCell 3 1) = .of .nat 3 ∧
    -- perNodeOffset 0 3 = count 0 2 = 1
    final.mem.cell (recvOffsetsCell 3 0) = .of .nat 1 ∧
    -- recvOffset 2 3 = count 0 2 + count 1 2 + count 2 2 = 1 + 3 + 1 = 5
    final.mem.cell (outOffCell 2 3) = .of .nat 5 ∧
    -- recvOffset 0 3 = count 0 0 + count 1 0 + count 2 0 = 1 + 0 + 2 = 3
    final.mem.cell (outOffCell 0 3) = .of .nat 3 := by
  obtain ⟨hcnt, hoff⟩ :=
    repaired_p8_complete sampleParams putCellWrites sampleParams_fits sampleInit_valid hrun hcomp
  refine ⟨hcnt, hoff, (hcnt 2 1).1, (hcnt 2 1).2, ?_, ?_, ?_, ?_⟩
  · simpa [Params.perNodeOffset, sampleParams, sampleCount, localRankOf, nodeOf, rankOf] using (hoff 3 1).1
  · simpa [Params.perNodeOffset, sampleParams, sampleCount, localRankOf, nodeOf, rankOf] using (hoff 3 0).1
  · simpa [Params.recvOffset, prefixSum, sampleParams, sampleCount] using (hoff 2 3).2
  · simpa [Params.recvOffset, prefixSum, sampleParams, sampleCount] using (hoff 0 3).2

/-! ## 4. P6 — Negative controls on the exact same parameterized `d3Launch` -/

/-- Missing `quiet` before `signal_op` (`withQuiet = false, shmemWaits = true`): reaches an
`InFlight` stale relay cell (`bf16Cell 7 ≠ bf16Cell 9`) and `Fault`, refuting `Safe`. -/
theorem d3_p6_no_quiet_stale_inflight_fault :
    (∃ sched mid,
      Run (d3Launch false true negParams putCellWrites)
        ((d3Launch false true negParams putCellWrites).initial negInit) sched mid ∧
      InFlight mid.trace (negParams.relayDataCell 0 3 0) ∧
      mid.mem.cell (negParams.relayDataCell 0 3 0) = bf16Cell 7 ∧
      negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 ∧
      Fault (d3Launch false true negParams putCellWrites) mid) ∧
    ¬ Safe (d3Launch false true negParams putCellWrites) negInit :=
  original_no_quiet_stale_inflight_fault putCellWrites

/-- Missing `quiet` before `signal_op` (`withQuiet = false, shmemWaits = true`): explicit signed
`DataRace`, `¬ DRF`, and `¬ ImplementsAll`. -/
theorem d3_p6_no_quiet_race_and_not_drf :
    (∃ sched final,
      Run (d3Launch false true negParams putCellWrites)
        ((d3Launch false true negParams putCellWrites).initial negInit) sched final ∧
      DataRace (d3Launch false true negParams putCellWrites) final.history) ∧
    ¬ DRF (d3Launch false true negParams putCellWrites) negInit ∧
    ¬ ImplementsAll (d3Launch false true negParams putCellWrites) negInit
      (Postcondition negParams negInit) :=
  ⟨original_no_quiet_race putCellWrites,
   original_no_quiet_not_drf putCellWrites,
   original_no_quiet_not_implements_all putCellWrites⟩

/-- Plain `.atomic .sys .acquire` wait at L236 (`withQuiet = true, shmemWaits = false`, A3/W1
conflict): explicit signed `DataRace`, `¬ DRF`, and `¬ ImplementsAll`. -/
theorem d3_p6_plain_wait_race_and_not_drf :
    (∃ sched final,
      Run (d3Launch true false negParams putCellWrites)
        ((d3Launch true false negParams putCellWrites).initial negInit) sched final ∧
      DataRace (d3Launch true false negParams putCellWrites) final.history) ∧
    ¬ DRF (d3Launch true false negParams putCellWrites) negInit ∧
    ¬ ImplementsAll (d3Launch true false negParams putCellWrites) negInit
      (Postcondition negParams negInit) :=
  ⟨original_plain_wait_race putCellWrites,
   original_plain_wait_not_drf putCellWrites,
   original_plain_wait_not_implements_all putCellWrites⟩

/-- Direct contrast on the exact same `negParams` and `negInit`: turning both repairs on
(`repairedLaunch = d3Launch true true`) restores `Safe`, `DRF`, `Completes`,
`CanCompleteFromEveryPrefix`, `ImplementsAll`, and exact `bf16Cell 9` delivery. -/
theorem d3_p6_repaired_same_fixture_passes :
    Safe (repairedLaunch negParams putCellWrites) negInit ∧
    DRF (repairedLaunch negParams putCellWrites) negInit ∧
    Completes (repairedLaunch negParams putCellWrites) negInit ∧
    CanCompleteFromEveryPrefix (repairedLaunch negParams putCellWrites) negInit ∧
    ImplementsAll (repairedLaunch negParams putCellWrites) negInit
      (Postcondition negParams negInit) ∧
    (∀ sched final,
      Run (repairedLaunch negParams putCellWrites)
        ((repairedLaunch negParams putCellWrites).initial negInit) sched final →
      Complete final →
      final.mem.cell (negParams.outputDataCell 0 3 0) = bf16Cell 9) := by
  refine ⟨repaired_safe negParams putCellWrites negParams_fits negInit_valid,
    repaired_drf negParams putCellWrites negParams_fits negInit_valid,
    repaired_completes negParams putCellWrites negParams_fits negInit_valid,
    repaired_can_complete_from_every_prefix negParams putCellWrites negParams_fits negInit_valid,
    repaired_implements_all negParams putCellWrites negParams_fits negInit_valid,
    fun sched final hrun hcomp => ?_⟩
  have hphys := (repaired_post negParams putCellWrites negParams_fits negInit_valid hrun hcomp).2.2.1
    0 3 0 (by decide)
  rw [hphys, negParams_sendDataCell_0_3]
  simp [negInit, inputCell]

/-! ## 5. Axiom and trust-assumption audits -/

#axiomsClean d3_repaired_sound
#axiomsClean d3_repaired_drf
#axiomsClean d3_repaired_safe
#axiomsClean d3_repaired_completes_and_liveness
#axiomsClean d3_repaired_implements_all
#axiomsClean d3_repaired_concrete_readback
#axiomsClean d3_p8_after_meta_wait
#axiomsClean d3_p8_after_compute_out_meta
#axiomsClean d3_p8_concrete_counts_and_offsets
#axiomsClean d3_p6_no_quiet_stale_inflight_fault
#axiomsClean d3_p6_no_quiet_race_and_not_drf
#axiomsClean d3_p6_plain_wait_race_and_not_drf
#axiomsClean d3_p6_repaired_same_fixture_passes

#print_trust_assumptions d3_repaired_sound
#print_trust_assumptions d3_repaired_drf
#print_trust_assumptions d3_repaired_safe
#print_trust_assumptions d3_repaired_completes_and_liveness
#print_trust_assumptions d3_repaired_implements_all
#print_trust_assumptions d3_repaired_concrete_readback
#print_trust_assumptions d3_p8_after_meta_wait
#print_trust_assumptions d3_p8_after_compute_out_meta
#print_trust_assumptions d3_p8_concrete_counts_and_offsets
#print_trust_assumptions d3_p6_no_quiet_stale_inflight_fault
#print_trust_assumptions d3_p6_no_quiet_race_and_not_drf
#print_trust_assumptions d3_p6_plain_wait_race_and_not_drf
#print_trust_assumptions d3_p6_repaired_same_fixture_passes

end VeriTile.Tests.Dist.D3RepairedModel
