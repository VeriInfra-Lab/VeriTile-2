import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedModel
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.OriginalRace
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D3 (`all_to_all_vdev_2d_offset_inter_node`) Repaired Model, P8, and P6 (`#185`)

Exercises only public exports (zero `open private`) of `Proofs/RepairedModel.lean` and
`Proofs/OriginalRace.lean` on the abstract event-level `#1451` C2/C3/C4/C6/C7 model (no source
connection), instantiated at **both `ShmemReach.ownRank` (E-NV15/E-NV26) and `ShmemReach.global`**.

**B2 Honesty Note (`.ownRank` and D2/LIT-c08):**
Under the signed VeriTile model (`Mode.Pairs` + `QuietCompletionEdge`), the C4/C6 repaired model
proves all P5 and P8 theorems for both `reach = .ownRank` and `reach = .global` because C4 places
every NVSHMEM wait (`metaSigCell` on `metaCta d` and `relaySigCell` on `metaCta rl`) on the
waiter's own rank (`p.space = .global o.rankOf`), and third-rank visibility from `metaCta rl` to
same-node peer `d` is carried in the model by `HB` transitivity through the CUDA `.atomic .sys`
edges of the L272 intra-node barrier (and `.atomic .gpu` edges of the L273 grid barrier). Whether
mixed-fabric InfiniBand + NVLink hardware guarantees that an IB-delivered payload observed via
NVSHMEM `signal_wait_until` at the relay is visible to a third rank across intra-node CUDA `.sys`
synchronization remains an open hardware/semantic obligation (D2/LIT-c08, `#1451`) outside what an
abstract model proves.

All line citations below use pinned upstream line numbers (pad zeroing L139, GR1 L178, C2
push-tail quiet L222–226, C3 metadata wait L236–237, C4 relay wait before L272, intra-node barrier
L272, C5/GR2 L273, C6 deleted reader poll L288–294 / L291, C7/GR3 L308, closing PE barrier L310):

1. **P5 — Repaired multi-node C4/C6 model on an asymmetric 2-node × 2-local-rank fixture
   (`sampleParams`, `H = 2`, `maxNumToken = 4`), for arbitrary `reach : ShmemReach` and explicitly
   instantiated at both `ShmemReach.ownRank` and `ShmemReach.global`:**
   - `d3_repaired_sound`: unconditional 7-field `SoundLaunch` (including M2 `RosterDiscipline`).
   - `d3_repaired_drf`, `d3_repaired_safe`: all-schedules `DRF` (zero `CountingEdge`s) and `Safe`.
   - `d3_repaired_completes_and_liveness`: `Completes` and `CanCompleteFromEveryPrefix`.
   - `d3_repaired_implements_all`: `ImplementsAll` against `Postcondition` (including signed S7
     `AllToAllV sampleParams.compactLayout` and exterior framing).
   - `d3_repaired_ownRank_full`, `d3_repaired_global_full`: explicit `.ownRank` and `.global`
     instantiations of the full P5 judgment bundle.
   - `d3_repaired_concrete_readback`: concrete nonzero BF16 `outputTensor` readbacks covering all
     four routing classes (self-route `0 → 0`, same-node cross-rank `0 → 1`, cross-node same-local
     `0 → 2`, and cross-node relay-pull `0 → 3` via relay `2` and `1 → 2` via relay `3`), plus
     exterior sentinel preservation (`sentinelAddr = 97`).

2. **P8 — Event-level metadata agreement (`CountsAgree` / `OffsetsAgree`) inside the P5 model:**
   - `d3_p8_after_meta_wait`: post-L236–237 C3 wait agreement on `recv_splits` and `recv_offsets`.
   - `d3_p8_after_compute_out_meta`: post-Phase 3 `computeOutMetaSeg` agreement on all four tables.
   - `d3_p8_concrete_counts_and_offsets`: `CountsAgree ∧ OffsetsAgree` at completion with concrete
     numerical checks on asymmetric `per_node_offsets` and `out_offsets` prefix sums.

3. **P6 — Single-repair-reverted negative controls on the exact same parameterized `d3Launch`
   (each testing the repaired model with one `#1451` repair reverted, not the unmodified original
   kernel), at both `.ownRank` and `.global`:**
   - `d3_p6_no_quiet_stale_inflight_fault`, `d3_p6_no_quiet_race_and_not_drf`: repaired model with
     C2 reverted (`withQuiet = false`, L222–226) reaches an `InFlight` stale relay cell
     (`bf16Cell 7 ≠ bf16Cell 9`), `Fault` (`¬ Safe`), signed `DataRace`, `¬ DRF`, `¬ ImplementsAll`.
   - `d3_p6_plain_wait_race_and_not_drf`: repaired model with C3 reverted (`shmemWaits = false`,
     L236–237 plain `.atomic .sys .acquire` wait, A3/W1 conflict) yields signed `DataRace`,
     `¬ DRF`, and `¬ ImplementsAll`.
   - `d3_p6_no_same_node_wait_stale_inflight_fault`, `d3_p6_no_same_node_wait_race_and_not_drf`:
     repaired model with C4's own-node wait reverted (`waitSameNode = false`, before L272 /
     mirroring the original's L288 `src_node == node_id` skip) reaches an `InFlight` stale relay
     cell on the same-node route `0 → 1`, `Fault` (`¬ Safe`), signed `DataRace`, `¬ DRF`,
     `¬ ImplementsAll`.
   - `d3_p6_repaired_same_fixture_passes`: on both `negParams`/`negInit` and
     `sameNodeParams`/`sameNodeInit`, enabling all repairs (`repairedLaunch`) restores `Safe`,
     `DRF`, `Completes`, `CanCompleteFromEveryPrefix`, `ImplementsAll`, and exact `bf16Cell 9`
     delivery. -/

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

/-! ## 2. P5 — Repaired multi-node C4/C6 model instantiations (`.ownRank` and `.global`) -/

theorem d3_repaired_sound (reach : ShmemReach) :
    SoundLaunch (repairedLaunch reach sampleParams putCellWrites) :=
  repaired_sound reach sampleParams putCellWrites

theorem d3_repaired_drf (reach : ShmemReach) :
    DRF (repairedLaunch reach sampleParams putCellWrites) sampleInit :=
  repaired_drf reach sampleParams putCellWrites sampleParams_fits sampleInit_valid

theorem d3_repaired_safe (reach : ShmemReach) :
    Safe (repairedLaunch reach sampleParams putCellWrites) sampleInit :=
  repaired_safe reach sampleParams putCellWrites sampleParams_fits sampleInit_valid

theorem d3_repaired_completes_and_liveness (reach : ShmemReach) :
    Completes (repairedLaunch reach sampleParams putCellWrites) sampleInit ∧
    CanCompleteFromEveryPrefix (repairedLaunch reach sampleParams putCellWrites) sampleInit :=
  ⟨repaired_completes reach sampleParams putCellWrites sampleParams_fits sampleInit_valid,
   repaired_can_complete_from_every_prefix reach sampleParams putCellWrites sampleParams_fits sampleInit_valid⟩

theorem d3_repaired_implements_all (reach : ShmemReach) :
    ImplementsAll (repairedLaunch reach sampleParams putCellWrites) sampleInit
      (Postcondition sampleParams sampleInit) :=
  repaired_implements_all reach sampleParams putCellWrites sampleParams_fits sampleInit_valid

/-- Explicit `ShmemReach.ownRank` (E-NV15/E-NV26) instantiation of the full P5 judgment bundle. -/
theorem d3_repaired_ownRank_full :
    SoundLaunch (repairedLaunch .ownRank sampleParams putCellWrites) ∧
    DRF (repairedLaunch .ownRank sampleParams putCellWrites) sampleInit ∧
    Safe (repairedLaunch .ownRank sampleParams putCellWrites) sampleInit ∧
    Completes (repairedLaunch .ownRank sampleParams putCellWrites) sampleInit ∧
    CanCompleteFromEveryPrefix (repairedLaunch .ownRank sampleParams putCellWrites) sampleInit ∧
    ImplementsAll (repairedLaunch .ownRank sampleParams putCellWrites) sampleInit
      (Postcondition sampleParams sampleInit) :=
  ⟨d3_repaired_sound .ownRank, d3_repaired_drf .ownRank, d3_repaired_safe .ownRank,
   (d3_repaired_completes_and_liveness .ownRank).1, (d3_repaired_completes_and_liveness .ownRank).2,
   d3_repaired_implements_all .ownRank⟩

/-- Explicit `ShmemReach.global` instantiation of the full P5 judgment bundle. -/
theorem d3_repaired_global_full :
    SoundLaunch (repairedLaunch .global sampleParams putCellWrites) ∧
    DRF (repairedLaunch .global sampleParams putCellWrites) sampleInit ∧
    Safe (repairedLaunch .global sampleParams putCellWrites) sampleInit ∧
    Completes (repairedLaunch .global sampleParams putCellWrites) sampleInit ∧
    CanCompleteFromEveryPrefix (repairedLaunch .global sampleParams putCellWrites) sampleInit ∧
    ImplementsAll (repairedLaunch .global sampleParams putCellWrites) sampleInit
      (Postcondition sampleParams sampleInit) :=
  ⟨d3_repaired_sound .global, d3_repaired_drf .global, d3_repaired_safe .global,
   (d3_repaired_completes_and_liveness .global).1, (d3_repaired_completes_and_liveness .global).2,
   d3_repaired_implements_all .global⟩

/-- Concrete readback on every completed run of `repairedLaunch reach sampleParams putCellWrites`
(for both `.ownRank` and `.global`): signed S7 `AllToAllV`, concrete nonzero BF16 values across all
four routing classes (self-route, same-node cross-rank, cross-node direct, cross-node relay-pull),
and exterior sentinel framing. -/
theorem d3_repaired_concrete_readback (reach : ShmemReach)
    {sched : Schedule} {final : Config Nat}
    (hrun : Run (repairedLaunch reach sampleParams putCellWrites)
      ((repairedLaunch reach sampleParams putCellWrites).initial sampleInit) sched final)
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
    repaired_post reach sampleParams putCellWrites sampleParams_fits sampleInit_valid hrun hcomp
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

theorem d3_p8_after_meta_wait (reach : ShmemReach)
    {sched : Schedule} {f : Config Nat}
    (hrun : Run (repairedLaunch reach sampleParams putCellWrites)
      ((repairedLaunch reach sampleParams putCellWrites).initial sampleInit) sched f)
    (d : Fin 4)
    (hwaited : ∀ s : Fin 4, ∀ k : Fin 2,
      (metaCta d, .wait (.word (metaSigCell d s k)) .ge 1 (.shmem .acquire)) ∈ f.trace) :
    ∀ s : Fin 4,
      f.mem.cell (recvSplitsCell d s) = .of .nat (sampleParams.count s d) ∧
      f.mem.cell (recvOffsetsCell d s) = .of .nat (sampleParams.perNodeOffset s d) :=
  repaired_p8_after_meta_wait reach sampleParams putCellWrites sampleParams_fits sampleInit_valid hrun d hwaited

theorem d3_p8_after_compute_out_meta (reach : ShmemReach)
    {sched : Schedule} {f : Config Nat}
    (hrun : Run (repairedLaunch reach sampleParams putCellWrites)
      ((repairedLaunch reach sampleParams putCellWrites).initial sampleInit) sched f)
    (d : Fin 4)
    (hseg : Occurrence.segment (metaCta d) (computeOutMetaReads d) (computeOutMetaWrites d) ∈ f.history) :
    ∀ s : Fin 4,
      f.mem.cell (recvSplitsCell d s) = .of .nat (sampleParams.count s d) ∧
      f.mem.cell (outSplitsCell d s) = .of .nat (sampleParams.count s d) ∧
      f.mem.cell (recvOffsetsCell d s) = .of .nat (sampleParams.perNodeOffset s d) ∧
      f.mem.cell (outOffCell d s) = .of .nat (sampleParams.recvOffset d s) :=
  repaired_p8_after_compute_out_meta reach sampleParams putCellWrites sampleParams_fits sampleInit_valid hrun d hseg

/-- Concrete P8 `CountsAgree` and `OffsetsAgree` at completion (for both `.ownRank` and `.global`)
with explicit asymmetric metadata readbacks. -/
theorem d3_p8_concrete_counts_and_offsets (reach : ShmemReach)
    {sched : Schedule} {final : Config Nat}
    (hrun : Run (repairedLaunch reach sampleParams putCellWrites)
      ((repairedLaunch reach sampleParams putCellWrites).initial sampleInit) sched final)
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
    repaired_p8_complete reach sampleParams putCellWrites sampleParams_fits sampleInit_valid hrun hcomp
  refine ⟨hcnt, hoff, (hcnt 2 1).1, (hcnt 2 1).2, ?_, ?_, ?_, ?_⟩
  · simpa [Params.perNodeOffset, sampleParams, sampleCount, localRankOf, nodeOf, rankOf] using (hoff 3 1).1
  · simpa [Params.perNodeOffset, sampleParams, sampleCount, localRankOf, nodeOf, rankOf] using (hoff 3 0).1
  · simpa [Params.recvOffset, prefixSum, sampleParams, sampleCount] using (hoff 2 3).2
  · simpa [Params.recvOffset, prefixSum, sampleParams, sampleCount] using (hoff 0 3).2

/-! ## 4. P6 — Single-repair-reverted negative controls on the exact same `d3Launch` -/

/-- Repaired model with C2 reverted (`withQuiet = false, shmemWaits = true, waitSameNode = true`,
L222–226): reaches an `InFlight` stale relay cell (`bf16Cell 7 ≠ bf16Cell 9`) and `Fault`, refuting
`Safe`, for arbitrary `reach : ShmemReach` (`.ownRank` and `.global`). -/
theorem d3_p6_no_quiet_stale_inflight_fault (reach : ShmemReach) :
    (∃ sched mid,
      Run (d3Launch false true reach negParams putCellWrites true)
        ((d3Launch false true reach negParams putCellWrites true).initial negInit) sched mid ∧
      InFlight mid.trace (negParams.relayDataCell 0 3 0) ∧
      mid.mem.cell (negParams.relayDataCell 0 3 0) = bf16Cell 7 ∧
      negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 ∧
      Fault (d3Launch false true reach negParams putCellWrites true) mid) ∧
    ¬ Safe (d3Launch false true reach negParams putCellWrites true) negInit :=
  original_no_quiet_stale_inflight_fault reach putCellWrites

/-- Repaired model with C2 reverted (`withQuiet = false`, L222–226): explicit signed `DataRace`,
`¬ DRF`, and `¬ ImplementsAll`. -/
theorem d3_p6_no_quiet_race_and_not_drf (reach : ShmemReach) :
    (∃ sched final,
      Run (d3Launch false true reach negParams putCellWrites true)
        ((d3Launch false true reach negParams putCellWrites true).initial negInit) sched final ∧
      DataRace (d3Launch false true reach negParams putCellWrites true) final.history) ∧
    ¬ DRF (d3Launch false true reach negParams putCellWrites true) negInit ∧
    ¬ ImplementsAll (d3Launch false true reach negParams putCellWrites true) negInit
      (Postcondition negParams negInit) :=
  ⟨original_no_quiet_race reach putCellWrites,
   original_no_quiet_not_drf reach putCellWrites,
   original_no_quiet_not_implements_all reach putCellWrites⟩

/-- Repaired model with C3 reverted (`withQuiet = true, shmemWaits = false, waitSameNode = true`,
L236–237 plain `.atomic .sys .acquire` wait, A3/W1 conflict): explicit signed `DataRace`, `¬ DRF`,
and `¬ ImplementsAll`. -/
theorem d3_p6_plain_wait_race_and_not_drf (reach : ShmemReach) :
    (∃ sched final,
      Run (d3Launch true false reach negParams putCellWrites true)
        ((d3Launch true false reach negParams putCellWrites true).initial negInit) sched final ∧
      DataRace (d3Launch true false reach negParams putCellWrites true) final.history) ∧
    ¬ DRF (d3Launch true false reach negParams putCellWrites true) negInit ∧
    ¬ ImplementsAll (d3Launch true false reach negParams putCellWrites true) negInit
      (Postcondition negParams negInit) :=
  ⟨original_plain_wait_race reach putCellWrites,
   original_plain_wait_not_drf reach putCellWrites,
   original_plain_wait_not_implements_all reach putCellWrites⟩

/-- Repaired model with C4's own-node wait reverted (`withQuiet = true, shmemWaits = true,
waitSameNode = false`, before L272 / mirroring the original's L288 `src_node == node_id` skip):
on `sameNodeParams` (`0 → 1` via relay `0`), reaches an `InFlight` stale relay cell and `Fault`,
refuting `Safe`. -/
theorem d3_p6_no_same_node_wait_stale_inflight_fault (reach : ShmemReach) :
    (∃ sched mid,
      Run (d3Launch true true reach sameNodeParams putCellWrites false)
        ((d3Launch true true reach sameNodeParams putCellWrites false).initial sameNodeInit) sched mid ∧
      InFlight mid.trace (sameNodeParams.relayDataCell 0 1 0) ∧
      mid.mem.cell (sameNodeParams.relayDataCell 0 1 0) = bf16Cell 7 ∧
      sameNodeInit.cell (sameNodeParams.sendDataCell 0 1 0) = bf16Cell 9 ∧
      Fault (d3Launch true true reach sameNodeParams putCellWrites false) mid) ∧
    ¬ Safe (d3Launch true true reach sameNodeParams putCellWrites false) sameNodeInit :=
  original_no_same_node_wait_stale_inflight_fault reach putCellWrites

/-- Repaired model with C4's own-node wait reverted (`waitSameNode = false`): explicit signed
`DataRace`, `¬ DRF`, and `¬ ImplementsAll` on `sameNodeParams`. -/
theorem d3_p6_no_same_node_wait_race_and_not_drf (reach : ShmemReach) :
    (∃ sched final,
      Run (d3Launch true true reach sameNodeParams putCellWrites false)
        ((d3Launch true true reach sameNodeParams putCellWrites false).initial sameNodeInit) sched final ∧
      DataRace (d3Launch true true reach sameNodeParams putCellWrites false) final.history) ∧
    ¬ DRF (d3Launch true true reach sameNodeParams putCellWrites false) sameNodeInit ∧
    ¬ ImplementsAll (d3Launch true true reach sameNodeParams putCellWrites false) sameNodeInit
      (Postcondition sameNodeParams sameNodeInit) :=
  ⟨original_no_same_node_wait_race reach putCellWrites,
   original_no_same_node_wait_not_drf reach putCellWrites,
   original_no_same_node_wait_not_implements_all reach putCellWrites⟩

/-- Explicit `.ownRank` and `.global` instantiation of all three P6 negative controls. -/
theorem d3_p6_ownRank_and_global_negatives :
    ¬ DRF (d3Launch false true .ownRank negParams putCellWrites true) negInit ∧
    ¬ DRF (d3Launch false true .global negParams putCellWrites true) negInit ∧
    ¬ DRF (d3Launch true false .ownRank negParams putCellWrites true) negInit ∧
    ¬ DRF (d3Launch true false .global negParams putCellWrites true) negInit ∧
    ¬ DRF (d3Launch true true .ownRank sameNodeParams putCellWrites false) sameNodeInit ∧
    ¬ DRF (d3Launch true true .global sameNodeParams putCellWrites false) sameNodeInit :=
  ⟨original_no_quiet_not_drf .ownRank putCellWrites,
   original_no_quiet_not_drf .global putCellWrites,
   original_plain_wait_not_drf .ownRank putCellWrites,
   original_plain_wait_not_drf .global putCellWrites,
   original_no_same_node_wait_not_drf .ownRank putCellWrites,
   original_no_same_node_wait_not_drf .global putCellWrites⟩

/-- Direct contrast on the exact same `negParams`/`negInit` and `sameNodeParams`/`sameNodeInit`
fixtures (for both `.ownRank` and `.global`): enabling all `#1451` repairs (`repairedLaunch =
d3Launch true true reach _ _ true`) restores `Safe`, `DRF`, `Completes`, `CanCompleteFromEveryPrefix`,
`ImplementsAll`, and exact `bf16Cell 9` delivery. -/
theorem d3_p6_repaired_same_fixture_passes (reach : ShmemReach) :
    Safe (repairedLaunch reach negParams putCellWrites) negInit ∧
    DRF (repairedLaunch reach negParams putCellWrites) negInit ∧
    Completes (repairedLaunch reach negParams putCellWrites) negInit ∧
    CanCompleteFromEveryPrefix (repairedLaunch reach negParams putCellWrites) negInit ∧
    ImplementsAll (repairedLaunch reach negParams putCellWrites) negInit
      (Postcondition negParams negInit) ∧
    (∀ sched final,
      Run (repairedLaunch reach negParams putCellWrites)
        ((repairedLaunch reach negParams putCellWrites).initial negInit) sched final →
      Complete final →
      final.mem.cell (negParams.outputDataCell 0 3 0) = bf16Cell 9) ∧
    Safe (repairedLaunch reach sameNodeParams putCellWrites) sameNodeInit ∧
    ImplementsAll (repairedLaunch reach sameNodeParams putCellWrites) sameNodeInit
      (Postcondition sameNodeParams sameNodeInit) ∧
    (∀ sched final,
      Run (repairedLaunch reach sameNodeParams putCellWrites)
        ((repairedLaunch reach sameNodeParams putCellWrites).initial sameNodeInit) sched final →
      Complete final →
      final.mem.cell (sameNodeParams.outputDataCell 0 1 0) = bf16Cell 9) := by
  refine ⟨repaired_safe reach negParams putCellWrites negParams_fits negInit_valid,
    repaired_drf reach negParams putCellWrites negParams_fits negInit_valid,
    repaired_completes reach negParams putCellWrites negParams_fits negInit_valid,
    repaired_can_complete_from_every_prefix reach negParams putCellWrites negParams_fits negInit_valid,
    repaired_implements_all reach negParams putCellWrites negParams_fits negInit_valid,
    fun sched final hrun hcomp => ?_,
    repaired_safe reach sameNodeParams putCellWrites sameNodeParams_fits sameNodeInit_valid,
    repaired_implements_all reach sameNodeParams putCellWrites sameNodeParams_fits sameNodeInit_valid,
    fun sched final hrun hcomp => ?_⟩
  · have hphys := (repaired_post reach negParams putCellWrites negParams_fits negInit_valid hrun hcomp).2.2.1
      0 3 0 (by decide)
    rw [hphys, negParams_sendDataCell_0_3]
    simp [negInit, negInitOf, inputCell]
  · have hphys := (repaired_post reach sameNodeParams putCellWrites sameNodeParams_fits sameNodeInit_valid hrun hcomp).2.2.1
      0 1 0 (by decide)
    rw [hphys, sameNodeParams_sendDataCell_0_1]
    simp [sameNodeInit, negInitOf, inputCell]

/-! ## 5. Axiom and trust-assumption audits -/

#axiomsClean d3_repaired_sound
#axiomsClean d3_repaired_drf
#axiomsClean d3_repaired_safe
#axiomsClean d3_repaired_completes_and_liveness
#axiomsClean d3_repaired_implements_all
#axiomsClean d3_repaired_ownRank_full
#axiomsClean d3_repaired_global_full
#axiomsClean d3_repaired_concrete_readback
#axiomsClean d3_p8_after_meta_wait
#axiomsClean d3_p8_after_compute_out_meta
#axiomsClean d3_p8_concrete_counts_and_offsets
#axiomsClean d3_p6_no_quiet_stale_inflight_fault
#axiomsClean d3_p6_no_quiet_race_and_not_drf
#axiomsClean d3_p6_plain_wait_race_and_not_drf
#axiomsClean d3_p6_no_same_node_wait_stale_inflight_fault
#axiomsClean d3_p6_no_same_node_wait_race_and_not_drf
#axiomsClean d3_p6_ownRank_and_global_negatives
#axiomsClean d3_p6_repaired_same_fixture_passes

#print_trust_assumptions d3_repaired_sound
#print_trust_assumptions d3_repaired_drf
#print_trust_assumptions d3_repaired_safe
#print_trust_assumptions d3_repaired_completes_and_liveness
#print_trust_assumptions d3_repaired_implements_all
#print_trust_assumptions d3_repaired_ownRank_full
#print_trust_assumptions d3_repaired_global_full
#print_trust_assumptions d3_repaired_concrete_readback
#print_trust_assumptions d3_p8_after_meta_wait
#print_trust_assumptions d3_p8_after_compute_out_meta
#print_trust_assumptions d3_p8_concrete_counts_and_offsets
#print_trust_assumptions d3_p6_no_quiet_stale_inflight_fault
#print_trust_assumptions d3_p6_no_quiet_race_and_not_drf
#print_trust_assumptions d3_p6_plain_wait_race_and_not_drf
#print_trust_assumptions d3_p6_no_same_node_wait_stale_inflight_fault
#print_trust_assumptions d3_p6_no_same_node_wait_race_and_not_drf
#print_trust_assumptions d3_p6_ownRank_and_global_negatives
#print_trust_assumptions d3_p6_repaired_same_fixture_passes

end VeriTile.Tests.Dist.D3RepairedModel
