import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingNoIntraBar
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D3 (`all_to_all_vdev_2d_offset_inter_node`) Forwarding Model WITHOUT `intraBar` (`#1506`)

Exercises ONLY public exports (**zero `open private`**) of `Proofs/ForwardingNoIntraBar.lean`
and `Proofs/ForwardingModel.lean` on the `#1451` Q-a (b) variant where L272/repaired L313
`intraBar` (`barrier_all_intra_node_atomic_cas_block`) and the masked CAS-word clear at
repaired L146 are deleted (`59` `metaCta` steps/round; roster holds ONLY `peBar` and
`gridBar 0..3`, zero `intraBar` counters):

1. **Concrete verified plan erasure equivalence (`d3_no_intrabar_plan_erasure`):**
   - `metaNoIntraRoundKinds = metaRoundKinds.filter isNotIntraBar` (59 vs 61 steps),
   - `metaNoIntraRoundSteps` = `(metaRoundSteps).filter isNotIntraBarStep`,
   - `metaNoIntraPlan 2` = `(metaPlan 2).filter isNotIntraBarStep`,
   - `fwdNoIntraBarRoster (intraBar n) = none` for both nodes `n : Fin 2`.
2. **Concrete completed-run judgment bundles from dirty initial signals (`meta_signal = 99`,
   `relay_signal = 42`, `fwd_signal = 7`, exterior sentinel `97`):**
   - `d3_no_intrabar_ownRank_k1`: `K = 1` at `reach = .ownRank` (`SoundLaunch`, `DRF`, `Safe`,
     `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`).
   - `d3_no_intrabar_ownRank_k2`: `K = 2` at `reach = .ownRank` (multi-round C8 signal reuse).
   - `d3_no_intrabar_global_k1` & `d3_no_intrabar_global_k2`: `K = 1` and `K = 2` at `reach = .global`.
   - `d3_no_intrabar_concrete_readback_k2`: concrete nonzero BF16 `outputTensor` readbacks across
     all 4 routing classes, post-launch signals `= 1`, and exterior sentinel framing (`= 97`).
   - `d3_no_intrabar_p8_concrete`: P8 `CountsAgree` & `OffsetsAgree` at completion.
   - `d3_no_intrabar_c8_reuse`: C8 shmem-only zeroing, cross-launch `HB`, and same-launch order at `.ownRank`.
   - `d3_no_intrabar_sequential_two_launch_reuse`: sequential 2-launch physical reuse at `.ownRank`.
3. **Must-fail control on `fwdNoIntraBarLaunch` (`fwdNoIntraBarDropRelayWaitLaunch`):**
   - `d3_no_intrabar_drop_relay_control_ownRank` and `d3_no_intrabar_drop_relay_control_global`:
     dropping only the C4 relay-signal waits on `fwdNoIntraBarLaunch` (while keeping Hop-1/Hop-2
     `quiet` and all other repairs enabled) preserves `SoundLaunch` yet produces a concrete
     reachable `DataRace` and refutes `DRF`, `Safe`, and `ImplementsAll`, whereas
     `fwdNoIntraBarLaunch` passes all of them on the exact same `noIntraNegParams`/`noIntraNegInit`
     fixture. -/

namespace VeriTile.Tests.Dist.D3ForwardingNoIntraBar

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ## 1. Concrete asymmetric 2-node × 2-local-rank fixture (`H = 2`, `maxNumToken = 4`, dirty signals) -/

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

def sentinelAddr : Addr := ⟨.global 1, "sentinel", 0⟩

theorem sentinelAddr_not_written (K : Nat) : ¬ WrittenCell K sampleParams sentinelAddr := by
  intro h
  rcases h with ⟨r, d, h1 | h1 | h1 | h1⟩ | ⟨l, _, d, s, h1 | h1⟩ | ⟨r, idx, h1⟩ |
      ⟨l, _, s, d, k, _, h1 | h1⟩ | ⟨s, d, k, _, h1⟩
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, perNodeOffCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, inOffCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, outSplitsCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, outOffCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, recvSplitsCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, recvOffsetsCell] at hr
  · have hr := congrArg Addr.region h1; unfold sigCellOf at hr; split_ifs at hr <;>
      simp [sentinelAddr, metaSigCell, relaySigCell, fwdSigCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, Params.relayDataCell, relayCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, Params.recvDataCell, recvCell] at hr
  · have hr := congrArg Addr.region h1; simp [sentinelAddr, Params.outputDataCell, outputCell] at hr

noncomputable def dirtySampleInit : DistState :=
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
      | .global _, { name := "meta_signal" }, _ => .of .nat 99
      | .global _, { name := "relay_signal" }, _ => .of .nat 42
      | .global _, { name := "fwd_signal" }, _ => .of .nat 7
      | .global 0, { name := "input" }, 0 => .of .bf16 (some 11)
      | .global 0, { name := "input" }, 1 => .of .bf16 (some 13)
      | .global 0, { name := "input" }, 4 => .of .bf16 (some 17)
      | .global 0, { name := "input" }, 5 => .of .bf16 (some 19)
      | .global 0, { name := "input" }, 6 => .of .bf16 (some 23)
      | .global 0, { name := "input" }, 7 => .of .bf16 (some 29)
      | .global 0, { name := "input" }, 10 => .of .bf16 (some 31)
      | .global 0, { name := "input" }, 11 => .of .bf16 (some 37)
      | .global 1, { name := "input" }, 6 => .of .bf16 (some 41)
      | .global 1, { name := "input" }, 7 => .of .bf16 (some 43)
      | .global 3, { name := "input" }, 0 => .of .bf16 (some 53)
      | .global 3, { name := "input" }, 1 => .of .bf16 (some 59)
      | .global 1, { name := "sentinel" }, 0 => .of .bf16 (some 97)
      | _, _, _ => .of .bf16 (some 7) }

theorem dirtySampleInit_valid : ValidInit sampleParams dirtySampleInit := by
  intro s d
  fin_cases s <;> fin_cases d <;> rfl

/-! ## 2. Concrete instantiation of the verified plan-erasure equivalence -/

theorem d3_no_intrabar_plan_erasure :
    metaNoIntraRoundKinds = metaRoundKinds.filter isNotIntraBar ∧
    metaNoIntraRoundKinds.length = 59 ∧
    metaRoundKinds.length = 61 ∧
    (∀ r : Fin 4, ∀ l : Nat,
      metaNoIntraRoundSteps .repaired sampleParams r l =
        (metaRoundSteps .repaired sampleParams r l).filter isNotIntraBarStep) ∧
    (∀ r : Fin 4,
      metaNoIntraPlan 2 .repaired sampleParams r =
        (metaPlan 2 .repaired sampleParams r).filter isNotIntraBarStep) ∧
    (∀ n : Fin 2, fwdNoIntraBarRoster (intraBar n) = none) :=
  ⟨noIntraBar_kinds_eq_filter, rfl, rfl,
   fun r l => noIntraBar_plan_eq_filter .repaired sampleParams r l,
   fun r => noIntraBar_multiPlan_eq_filter 2 .repaired sampleParams r,
   fwdNoIntraBarRoster_intraBar⟩

/-! ## 3. Completed-run bundles: `K = 1` & `K = 2` at `reach = .ownRank` and `reach = .global` -/

theorem d3_no_intrabar_ownRank_k1 :
    SoundLaunch (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) ∧
    DRF (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Safe (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Completes (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit
      (Postcondition 1 sampleParams dirtySampleInit) :=
  ⟨fwdNoIntraBar_sound 1 .repaired .ownRank sampleParams putCellWrites,
   fwdNoIntraBar_drf 1 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_safe 1 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_completes 1 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_can_complete 1 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_implements_all 1 (by decide) .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid⟩

theorem d3_no_intrabar_ownRank_k2 :
    SoundLaunch (fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites) ∧
    DRF (fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Safe (fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Completes (fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites) dirtySampleInit
      (Postcondition 2 sampleParams dirtySampleInit) :=
  ⟨fwdNoIntraBar_sound 2 .repaired .ownRank sampleParams putCellWrites,
   fwdNoIntraBar_drf 2 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_safe 2 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_completes 2 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_can_complete 2 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_implements_all 2 (by decide) .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid⟩

theorem d3_no_intrabar_global_k1 :
    SoundLaunch (fwdNoIntraBarLaunch 1 .repaired .global sampleParams putCellWrites) ∧
    DRF (fwdNoIntraBarLaunch 1 .repaired .global sampleParams putCellWrites) dirtySampleInit ∧
    Safe (fwdNoIntraBarLaunch 1 .repaired .global sampleParams putCellWrites) dirtySampleInit ∧
    Completes (fwdNoIntraBarLaunch 1 .repaired .global sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (fwdNoIntraBarLaunch 1 .repaired .global sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (fwdNoIntraBarLaunch 1 .repaired .global sampleParams putCellWrites) dirtySampleInit
      (Postcondition 1 sampleParams dirtySampleInit) :=
  ⟨fwdNoIntraBar_sound 1 .repaired .global sampleParams putCellWrites,
   fwdNoIntraBar_drf 1 .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_safe 1 .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_completes 1 .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_can_complete 1 .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_implements_all 1 (by decide) .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid⟩

theorem d3_no_intrabar_global_k2 :
    SoundLaunch (fwdNoIntraBarLaunch 2 .repaired .global sampleParams putCellWrites) ∧
    DRF (fwdNoIntraBarLaunch 2 .repaired .global sampleParams putCellWrites) dirtySampleInit ∧
    Safe (fwdNoIntraBarLaunch 2 .repaired .global sampleParams putCellWrites) dirtySampleInit ∧
    Completes (fwdNoIntraBarLaunch 2 .repaired .global sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (fwdNoIntraBarLaunch 2 .repaired .global sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (fwdNoIntraBarLaunch 2 .repaired .global sampleParams putCellWrites) dirtySampleInit
      (Postcondition 2 sampleParams dirtySampleInit) :=
  ⟨fwdNoIntraBar_sound 2 .repaired .global sampleParams putCellWrites,
   fwdNoIntraBar_drf 2 .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_safe 2 .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_completes 2 .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_can_complete 2 .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   fwdNoIntraBar_implements_all 2 (by decide) .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid⟩

/-! ## 4. Concrete BF16 readback, P8 agreement, C8 reuse, and sequential reuse (`.ownRank`) -/

theorem d3_no_intrabar_concrete_readback_k2
    {sched : Schedule} {final : Config Nat}
    (hrun : Run (fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites)
      ((fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final)
    (hcomp : Complete final) :
    AllToAllV sampleParams.compactLayout (inputTensor sampleParams dirtySampleInit)
      (outputTensor sampleParams final.mem) ∧
    outputTensor sampleParams final.mem 0 (0, ⟨0, by decide⟩) = 11 ∧
    outputTensor sampleParams final.mem 0 (0, ⟨1, by decide⟩) = 13 ∧
    outputTensor sampleParams final.mem 1 (1, ⟨0, by decide⟩) = 17 ∧
    outputTensor sampleParams final.mem 1 (1, ⟨1, by decide⟩) = 19 ∧
    outputTensor sampleParams final.mem 2 (0, ⟨0, by decide⟩) = 23 ∧
    outputTensor sampleParams final.mem 2 (0, ⟨1, by decide⟩) = 29 ∧
    outputTensor sampleParams final.mem 3 (1, ⟨0, by decide⟩) = 31 ∧
    outputTensor sampleParams final.mem 3 (1, ⟨1, by decide⟩) = 37 ∧
    outputTensor sampleParams final.mem 2 (3, ⟨0, by decide⟩) = 41 ∧
    outputTensor sampleParams final.mem 2 (3, ⟨1, by decide⟩) = 43 ∧
    outputTensor sampleParams final.mem 0 (3, ⟨0, by decide⟩) = 53 ∧
    outputTensor sampleParams final.mem 0 (3, ⟨1, by decide⟩) = 59 ∧
    final.mem.cell (metaSigCell 3 0 0) = .of .nat 1 ∧
    final.mem.cell (relaySigCell 2 0) = .of .nat 1 ∧
    final.mem.cell (fwdSigCell 3 0) = .of .nat 1 ∧
    final.mem.cell sentinelAddr = .of .bf16 (some 97) := by
  obtain ⟨_, _, _, ha2a, hsigs, hframe⟩ :=
    fwdNoIntraBar_post 2 (by decide) .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid hrun hcomp
  refine ⟨ha2a, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 0 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 0 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 1 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 1 1 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 2 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 2 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 3 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 0 3 1 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 1 2 2 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 1 2 2 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 3 0 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum,
      sampleParams, sampleCount, inputTensor, inputCell, cellReal, dirtySampleInit] using
      ha2a 3 0 0 (by decide) ⟨1, by decide⟩
  · simpa [sigCellOf_meta] using hsigs 3 ⟨0, by decide⟩
  · simpa [sigCellOf_relay] using hsigs 2 ⟨8, by decide⟩
  · simpa [sigCellOf_fwd] using hsigs 3 ⟨10, by decide⟩
  · rw [hframe sentinelAddr (sentinelAddr_not_written 2)]; rfl

theorem d3_no_intrabar_c8_zeroing_shmem_only :
    (∀ (r : Fin 4) (l : Nat) (idx : Fin 12),
      (metaNoIntraRepStep sampleParams r l ⟨idx.val, by have := idx.isLt; omega⟩).emit.event =
        .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩) ∧
    (∀ sched final,
      Run (fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites)
        ((fwdNoIntraBarLaunch 2 .repaired .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final →
      ∀ (i : Nat) (x : Occurrence),
        final.history[i]? = some x →
        ∀ (r : Fin 4) (idx : Fin 12) (k : AccessKind) (m : Mode),
          x.access (sigCellOf r idx) k m → ∃ o, m = .shmem o) :=
  fwdNoIntraBar_c8_zeroing_shmem_only 2 .ownRank sampleParams putCellWrites
    sampleParams_fits dirtySampleInit_valid

theorem d3_no_intrabar_p8_concrete
    {sched : Schedule} {final : Config Nat}
    (hrun : Run (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites)
      ((fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final)
    (hcomp : Complete final) :
    CountsAgree 0 sampleParams final.mem ∧
    OffsetsAgree 0 sampleParams final.mem ∧
    final.mem.cell (recvSplitsCell 0 2 1) = .of .nat 3 ∧
    final.mem.cell (outSplitsCell 2 1) = .of .nat 3 ∧
    final.mem.cell (recvOffsetsCell 0 3 1) = .of .nat 3 ∧
    final.mem.cell (outOffCell 2 3) = .of .nat 5 := by
  obtain ⟨hcnt, hoff⟩ :=
    forwardingNoIntraBar_p8_complete .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid hrun hcomp
  refine ⟨hcnt, hoff, (hcnt 2 1).1, (hcnt 2 1).2, ?_, ?_⟩
  · simpa [Params.perNodeOffset, sampleParams, sampleCount, localRankOf, nodeOf, rankOf] using (hoff 3 1).1
  · simpa [Params.recvOffset, prefixSum, sampleParams, sampleCount] using (hoff 2 3).2

theorem d3_no_intrabar_sequential_two_launch_reuse
    {sched₀ : Schedule} {f₀ : Config Nat}
    (run₀ : Run (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites)
      ((fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched₀ f₀)
    (hcomp₀ : Complete f₀) :
    ValidInit sampleParams f₀.mem ∧
    (∀ r : Fin 4, ∀ idx : Fin 12, f₀.mem.cell (sigCellOf r idx) = .of .nat 1) ∧
    Safe (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) f₀.mem ∧
    CanCompleteFromEveryPrefix (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) f₀.mem ∧
    Completes (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) f₀.mem ∧
    ImplementsAll (fwdNoIntraBarLaunch 1 .repaired .ownRank sampleParams putCellWrites) f₀.mem
      (Postcondition 1 sampleParams dirtySampleInit) :=
  fwdNoIntraBar_sequential_two_launch_reuse .ownRank sampleParams putCellWrites
    sampleParams_fits dirtySampleInit_valid run₀ hcomp₀

/-! ## 5. Concrete must-fail control (`SoundLaunch ∧ ¬ DRF`) and positive contrast on the same fixture -/

theorem d3_no_intrabar_drop_relay_control (reach : ShmemReach) :
    SoundLaunch (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams putCellWrites) ∧
    (∃ sched final,
      Run (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams putCellWrites)
        ((fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams putCellWrites).initial noIntraNegInit)
        sched final ∧
      DataRace (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams putCellWrites) final.history) ∧
    ¬ DRF (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams putCellWrites) noIntraNegInit ∧
    ¬ Safe (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams putCellWrites) noIntraNegInit ∧
    ¬ ImplementsAll (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams putCellWrites) noIntraNegInit
      (Postcondition 1 noIntraNegParams noIntraNegInit) :=
  ⟨fwdNoIntraBarDropRelay_sound 1 .repaired reach noIntraNegParams putCellWrites,
   fwdNoIntraBarDropRelay_race reach putCellWrites,
   fwdNoIntraBarDropRelay_not_drf reach putCellWrites,
   (fwdNoIntraBarDropRelay_stale_and_race reach putCellWrites).2.2.2.1,
   (fwdNoIntraBarDropRelay_stale_and_race reach putCellWrites).2.2.2.2⟩

theorem d3_no_intrabar_drop_relay_control_ownRank_and_global :
    (SoundLaunch (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired .ownRank noIntraNegParams putCellWrites) ∧
     ¬ DRF (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired .ownRank noIntraNegParams putCellWrites) noIntraNegInit) ∧
    (SoundLaunch (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired .global noIntraNegParams putCellWrites) ∧
     ¬ DRF (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired .global noIntraNegParams putCellWrites) noIntraNegInit) ∧
    -- Direct contrast on the exact same `noIntraNegParams` / `noIntraNegInit` fixture:
    (SoundLaunch (fwdNoIntraBarLaunch 1 .repaired .ownRank noIntraNegParams putCellWrites) ∧
     DRF (fwdNoIntraBarLaunch 1 .repaired .ownRank noIntraNegParams putCellWrites) noIntraNegInit ∧
     Safe (fwdNoIntraBarLaunch 1 .repaired .ownRank noIntraNegParams putCellWrites) noIntraNegInit ∧
     Completes (fwdNoIntraBarLaunch 1 .repaired .ownRank noIntraNegParams putCellWrites) noIntraNegInit ∧
     CanCompleteFromEveryPrefix (fwdNoIntraBarLaunch 1 .repaired .ownRank noIntraNegParams putCellWrites) noIntraNegInit ∧
     ImplementsAll (fwdNoIntraBarLaunch 1 .repaired .ownRank noIntraNegParams putCellWrites) noIntraNegInit
       (Postcondition 1 noIntraNegParams noIntraNegInit)) :=
  ⟨⟨(d3_no_intrabar_drop_relay_control .ownRank).1, (d3_no_intrabar_drop_relay_control .ownRank).2.2.1⟩,
   ⟨(d3_no_intrabar_drop_relay_control .global).1, (d3_no_intrabar_drop_relay_control .global).2.2.1⟩,
   ⟨fwdNoIntraBar_sound 1 .repaired .ownRank noIntraNegParams putCellWrites,
    fwdNoIntraBar_drf 1 .ownRank noIntraNegParams putCellWrites noIntraNegParams_fits noIntraNegInit_valid,
    fwdNoIntraBar_safe 1 .ownRank noIntraNegParams putCellWrites noIntraNegParams_fits noIntraNegInit_valid,
    fwdNoIntraBar_completes 1 .ownRank noIntraNegParams putCellWrites noIntraNegParams_fits noIntraNegInit_valid,
    fwdNoIntraBar_can_complete 1 .ownRank noIntraNegParams putCellWrites noIntraNegParams_fits noIntraNegInit_valid,
    fwdNoIntraBar_implements_all 1 (by decide) .ownRank noIntraNegParams putCellWrites noIntraNegParams_fits noIntraNegInit_valid⟩⟩

/-! ## 6. Axiom and trust-assumption audits -/

#axiomsClean d3_no_intrabar_plan_erasure
#axiomsClean d3_no_intrabar_ownRank_k1
#axiomsClean d3_no_intrabar_ownRank_k2
#axiomsClean d3_no_intrabar_global_k1
#axiomsClean d3_no_intrabar_global_k2
#axiomsClean d3_no_intrabar_concrete_readback_k2
#axiomsClean d3_no_intrabar_c8_zeroing_shmem_only
#axiomsClean d3_no_intrabar_p8_concrete
#axiomsClean d3_no_intrabar_sequential_two_launch_reuse
#axiomsClean d3_no_intrabar_drop_relay_control
#axiomsClean d3_no_intrabar_drop_relay_control_ownRank_and_global

#print_trust_assumptions d3_no_intrabar_plan_erasure
#print_trust_assumptions d3_no_intrabar_ownRank_k1
#print_trust_assumptions d3_no_intrabar_ownRank_k2
#print_trust_assumptions d3_no_intrabar_global_k1
#print_trust_assumptions d3_no_intrabar_global_k2
#print_trust_assumptions d3_no_intrabar_concrete_readback_k2
#print_trust_assumptions d3_no_intrabar_c8_zeroing_shmem_only
#print_trust_assumptions d3_no_intrabar_p8_concrete
#print_trust_assumptions d3_no_intrabar_sequential_two_launch_reuse
#print_trust_assumptions d3_no_intrabar_drop_relay_control
#print_trust_assumptions d3_no_intrabar_drop_relay_control_ownRank_and_global

end VeriTile.Tests.Dist.D3ForwardingNoIntraBar
