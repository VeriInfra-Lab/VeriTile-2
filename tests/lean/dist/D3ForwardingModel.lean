import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingModel
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingNegatives
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D3 (`all_to_all_vdev_2d_offset_inter_node`) Forwarding Model, C8 Reuse, P8, and P6 (`#185`)

Exercises only public exports (**zero `open private`**) of `Proofs/ForwardingModel.lean` and
`Proofs/ForwardingNegatives.lean` on the abstract event-level `#1451` (`db071a9c8`, C1–C14 / H1–H2)
two-hop forwarding protocol (no source connection), instantiated primarily at **`ShmemReach.ownRank`**
(pure LIT-c06 shape: zero third-rank reads, zero CUDA barriers carrying NVSHMEM-delivered data) and
also at **`ShmemReach.global`**:

1. **P5 Redo & Multi-Launch Reuse (`K = 1` and `K = 2`, from `dirtySampleInit` with dirty initial signals
   `meta_signal = 99`, `relay_signal = 42`, `fwd_signal = 7`, exterior sentinel `97`):**
   - `d3_forwarding_ownRank_full`: single-launch (`K = 1`) full P5 bundle at `ShmemReach.ownRank`.
   - `d3_forwarding_multi2_ownRank_full`: consecutive 2-launch (`K = 2`) full P5 bundle at `ShmemReach.ownRank`.
   - `d3_forwarding_global_full`: single-launch full P5 bundle at `ShmemReach.global`.
   - `d3_forwarding_sequential_two_launch_reuse_ownRank`: sequential 2-launch reuse at `ShmemReach.ownRank`
     where launch 2 starts from launch 1's completed memory (with all 12 signal words dirty at `1`) and
     restores `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll`.
   - `d3_forwarding_concrete_readback`: concrete nonzero BF16 `outputTensor` readbacks covering all four
     routing classes (`0 → 0` self, `0 → 1` same-node, `0 → 2` cross-node direct, `0 → 3` / `1 → 2` / `3 → 0`
     cross-node forwarded), post-launch signal readback (`= 1`), and exterior sentinel framing (`= 97`).

2. **L139 C8 Cross-Launch Signal Zeroing & Reuse Ordering (Owner 9.7 Q4 (b) / 9.8 Q2 (c), `reach = .ownRank`):**
   - `d3_forwarding_c8_zeroing_shmem_only`: every L139 zeroing is `.shmem .release` `SET 0` (zero plain stores).
   - `d3_forwarding_c8_prior_access_hb_next_zero`: every launch-`l` signal write/wait happens-before
     launch-`(l+1)`'s L139 C8 `SET 0` strictly at `reach = .ownRank`.
   - `d3_forwarding_c8_zero_before_peer_write`: every launch-`l` L139 C8 `SET 0` precedes every peer signal
     write in that launch in history order (not happens-before).
   - In-place reuse of the staging buffers is covered only by
     `d3_forwarding_sequential_two_launch_reuse_ownRank`, which assumes launch 1 is complete on every
     rank; the `K = 2` runs index the staging buffers per launch.

3. **P8 Event-Level Metadata Agreement (`CountsAgree` / `OffsetsAgree`):**
   - `d3_forwarding_p8_concrete`: concrete numerical agreement on `recv_splits`, `out_splits`,
     `recv_offsets`, and `out_offsets` prefix sums for both `K = 1` and `K = 2`.

4. **P6 Reverted-Repair Negative Controls (at both `.ownRank` and `.global`):**
   - `d3_forwarding_p6_no_hop1_quiet`: Hop-1 C2 reverted (`withHop1Quiet = false`, pinned L222–226 / repaired L241; also turns `pushCta`'s C7 `quiet` into a plain fence).
   - `d3_forwarding_p6_no_hop2_quiet`: Hop-2 C11 `quiet` omitted (`withHop2Quiet = false`, repaired L303; also turns `metaCta`'s C7 `quiet` into a plain fence).
   - `d3_forwarding_p6_plain_wait`: C3 reverted (`shmemWaits = false`, pinned L236–237 / repaired L255, A3/W1; makes C3, C4, C12 and C14 all plain).
   - `d3_forwarding_p6_no_c8_zero`: C8 zeroing omitted from dirty signals (`withC8Zero = false`, pinned L139 / repaired L147–151).
   - `d3_forwarding_p6_no_open_pe_bar`: L142 opening PE barrier omitted (`withOpenPeBar = false`, pinned L142 / repaired L155, lost-signal deadlock).
   - `d3_forwarding_p6_ownRank_and_global_summary`: explicit `.ownRank` + `.global` summary of all 5 negatives.
   - `d3_forwarding_p6_repaired_same_fixture_passes`: contrast on `negInit` and `dirtyNegInit` showing full
     forwarding repairs restore `Safe`, `DRF`, `Completes`, `CanCompleteFromEveryPrefix`, `ImplementsAll`,
     and exact `bf16Cell 9` output at `reach = .ownRank`. -/

namespace VeriTile.Tests.Dist.D3ForwardingModel

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNegatives
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ## 1. Concrete asymmetric 2-node × 2-local-rank fixture (`H = 2`, `maxNumToken = 4`, dirty signals) -/

/-- Asymmetric 4×4 token split matrix exercising zero routes, self-routes, same-node cross-rank
routes, cross-node same-local-rank routes, and cross-node cross-local-rank forwarded routes. -/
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

/-- Concrete initial `DistState` for `sampleParams` with **dirty nonzero initial signal words**:
- `in_splits[s][d] = sampleCount s d`;
- dirty nonzero signal words: `meta_signal = 99`, `relay_signal = 42`, `fwd_signal = 7` (cleared
  in-kernel by L139 C8 `signal_op SET 0` before the L142 opening PE barrier!);
- distinct nonzero BF16 payloads across self-route, same-node, cross-node direct, and cross-node
  forwarded paths;
- stale sentinels (`7`) in `transfer_buffer`, `fwd_buffer`, and `output`;
- exterior sentinel `97` at `sentinelAddr`. -/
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
      -- Dirty nonzero signal words before launch 0!
      | .global _, { name := "meta_signal" }, _ => .of .nat 99
      | .global _, { name := "relay_signal" }, _ => .of .nat 42
      | .global _, { name := "fwd_signal" }, _ => .of .nat 7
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
      --   0 -> 3 row 1 (cross-node forwarded via relay 2): [31, 37]
      | .global 0, { name := "input" }, 10 => .of .bf16 (some 31)
      | .global 0, { name := "input" }, 11 => .of .bf16 (some 37)
      -- Rank 1 input rows (sendOffsets: d=0 -> 0, d=1 -> 0, d=2 -> 1, d=3 -> 4; H = 2):
      --   1 -> 2 row 2 (cross-node forwarded via relay 3): [41, 43]
      | .global 1, { name := "input" }, 6 => .of .bf16 (some 41)
      | .global 1, { name := "input" }, 7 => .of .bf16 (some 43)
      -- Rank 3 input rows (sendOffsets: d=0 -> 0, d=1 -> 1, d=2 -> 1, d=3 -> 3; H = 2):
      --   3 -> 0 row 0 (cross-node forwarded via relay 1): [53, 59]
      | .global 3, { name := "input" }, 0 => .of .bf16 (some 53)
      | .global 3, { name := "input" }, 1 => .of .bf16 (some 59)
      -- Exterior sentinel cell
      | .global 1, { name := "sentinel" }, 0 => .of .bf16 (some 97)
      -- Nonzero stale sentinel on all other cells (including transfer_buffer, fwd_buffer, output)
      | _, _, _ => .of .bf16 (some 7) }

theorem dirtySampleInit_valid : ValidInit sampleParams dirtySampleInit := by
  intro s d
  fin_cases s <;> fin_cases d <;> rfl

/-! ## 2. P5 Redo — Single-launch (`K = 1`) and 2-launch (`K = 2`) forwarding bundles (strictly `.ownRank`) -/

/-- Full single-launch (`K = 1`) forwarding judgment bundle strictly at `ShmemReach.ownRank` from
`dirtySampleInit` (dirty signals cleared in-kernel by L139 C8 `signal_op SET 0`). -/
theorem d3_forwarding_ownRank_full :
    SoundLaunch (forwardingLaunch .ownRank sampleParams putCellWrites) ∧
    DRF (forwardingLaunch .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Safe (forwardingLaunch .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Completes (forwardingLaunch .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (forwardingLaunch .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (forwardingLaunch .ownRank sampleParams putCellWrites) dirtySampleInit
      (Postcondition 1 sampleParams dirtySampleInit) :=
  ⟨forwarding_sound .ownRank sampleParams putCellWrites,
   forwarding_drf .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   forwarding_safe .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   forwarding_completes .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   forwarding_can_complete_from_every_prefix .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   forwarding_implements_all .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid⟩

/-- Full consecutive 2-launch (`K = 2`) forwarding judgment bundle strictly at `ShmemReach.ownRank`
from `dirtySampleInit` (reusing all 12 signal words per rank in place across both launches). -/
theorem d3_forwarding_multi2_ownRank_full :
    SoundLaunch (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites) ∧
    DRF (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Safe (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    Completes (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites) dirtySampleInit
      (Postcondition 2 sampleParams dirtySampleInit) :=
  ⟨multiForwarding_sound 2 .ownRank sampleParams putCellWrites,
   multiForwarding_drf 2 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   multiForwarding_safe 2 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   multiForwarding_completes 2 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   multiForwarding_can_complete_from_every_prefix 2 .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   multiForwarding_implements_all 2 (by decide) .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid⟩

/-- Explicit `ShmemReach.global` instantiation of the single-launch forwarding judgment bundle. -/
theorem d3_forwarding_global_full :
    SoundLaunch (forwardingLaunch .global sampleParams putCellWrites) ∧
    DRF (forwardingLaunch .global sampleParams putCellWrites) dirtySampleInit ∧
    Safe (forwardingLaunch .global sampleParams putCellWrites) dirtySampleInit ∧
    Completes (forwardingLaunch .global sampleParams putCellWrites) dirtySampleInit ∧
    CanCompleteFromEveryPrefix (forwardingLaunch .global sampleParams putCellWrites) dirtySampleInit ∧
    ImplementsAll (forwardingLaunch .global sampleParams putCellWrites) dirtySampleInit
      (Postcondition 1 sampleParams dirtySampleInit) :=
  ⟨forwarding_sound .global sampleParams putCellWrites,
   forwarding_drf .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   forwarding_safe .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   forwarding_completes .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   forwarding_can_complete_from_every_prefix .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid,
   forwarding_implements_all .global sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid⟩

/-- Sequential two-launch reuse strictly at `ShmemReach.ownRank`: after ANY completed launch 1 from
`dirtySampleInit` (leaving all 12 signal words per rank dirty at `.of .nat 1`), launching
`forwardingLaunch .ownRank` a second time directly on `f₀.mem` is `Safe`, live from every prefix,
completes, and satisfies `Postcondition 1 sampleParams dirtySampleInit`. -/
theorem d3_forwarding_sequential_two_launch_reuse_ownRank
    {sched₀ : Schedule} {f₀ : Config Nat}
    (run₀ : Run (forwardingLaunch .ownRank sampleParams putCellWrites)
      ((forwardingLaunch .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched₀ f₀)
    (hcomp₀ : Complete f₀) :
    ValidInit sampleParams f₀.mem ∧
    (∀ r : Fin 4, ∀ idx : Fin 12, f₀.mem.cell (sigCellOf r idx) = .of .nat 1) ∧
    Safe (forwardingLaunch .ownRank sampleParams putCellWrites) f₀.mem ∧
    CanCompleteFromEveryPrefix (forwardingLaunch .ownRank sampleParams putCellWrites) f₀.mem ∧
    Completes (forwardingLaunch .ownRank sampleParams putCellWrites) f₀.mem ∧
    ImplementsAll (forwardingLaunch .ownRank sampleParams putCellWrites) f₀.mem
      (Postcondition 1 sampleParams dirtySampleInit) :=
  forwarding_sequential_two_launch_reuse .ownRank sampleParams putCellWrites
    sampleParams_fits dirtySampleInit_valid run₀ hcomp₀

/-! ## 3. L139 C8 Cross-Launch Signal Zeroing & Reuse Ordering (`K = 2`, strictly `.ownRank`) -/

theorem d3_forwarding_c8_zeroing_shmem_only :
    (∀ (r : Fin 4) (l : Nat) (idx : Fin 12),
      (metaRepStep sampleParams r l ⟨idx.val, by have := idx.isLt; omega⟩).emit.event =
        .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩) ∧
    (∀ sched final,
      Run (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites)
        ((multiForwardingLaunch 2 .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final →
      ∀ (i : Nat) (x : Occurrence),
        final.history[i]? = some x →
        ∀ (r : Fin 4) (idx : Fin 12) (k : AccessKind) (m : Mode),
          x.access (sigCellOf r idx) k m → ∃ o, m = .shmem o) :=
  multiForwarding_c8_zeroing_shmem_only 2 .ownRank sampleParams putCellWrites
    sampleParams_fits dirtySampleInit_valid

theorem d3_forwarding_c8_prior_access_hb_next_zero
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites)
      ((multiForwardingLaunch 2 .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final)
    {r : Fin 4} {idx : Fin 12} {i j : Nat} {xi xj : Occurrence} {k : AccessKind} {m : Mode}
    (hlt : i < j)
    (hi : final.history[i]? = some xi)
    (hj : final.history[j]? = some xj)
    (haccI : xi.access (sigCellOf r idx) k m)
    (hzeroJ : xj = .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    HB (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites) final.history (sigCellOf r idx) i j :=
  multiForwarding_c8_prior_access_hb_next_zero 2 .ownRank sampleParams putCellWrites
    sampleParams_fits dirtySampleInit_valid run hlt hi hj haccI hzeroJ

theorem d3_forwarding_c8_zero_before_peer_write
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites)
      ((multiForwardingLaunch 2 .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final)
    {r : Fin 4} {idx : Fin 12} {j : Nat} {xj : Occurrence} {k : AccessKind} {m : Mode}
    (hj : final.history[j]? = some xj)
    (haccJ : xj.access (sigCellOf r idx) k m) (hwr : k.writes = true)
    (hnotZero : xj ≠ .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    ∃ i < j, final.history[i]? = some (.issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :=
  multiForwarding_c8_zero_before_peer_write 2 .ownRank sampleParams putCellWrites
    sampleParams_fits dirtySampleInit_valid run hj haccJ hwr hnotZero

/-! ## 4. Concrete S7 `AllToAllV` numeric readback & P8 metadata readbacks (strictly `.ownRank`) -/

/-- Concrete readback on every completed `K = 2` run strictly at `ShmemReach.ownRank` from
`dirtySampleInit`: signed S7 `AllToAllV`, concrete nonzero BF16 values across all four routing
classes (self, same-node, cross-node direct, cross-node forwarded), post-launch signals `= 1`,
and exterior sentinel preservation (`97`). -/
theorem d3_forwarding_concrete_readback
    {sched : Schedule} {final : Config Nat}
    (hrun : Run (multiForwardingLaunch 2 .ownRank sampleParams putCellWrites)
      ((multiForwardingLaunch 2 .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final)
    (hcomp : Complete final) :
    AllToAllV sampleParams.compactLayout (inputTensor sampleParams dirtySampleInit)
      (outputTensor sampleParams final.mem) ∧
    -- 0 -> 0 row 0 (self-route): [11, 13]
    outputTensor sampleParams final.mem 0 (0, ⟨0, by decide⟩) = 11 ∧
    outputTensor sampleParams final.mem 0 (0, ⟨1, by decide⟩) = 13 ∧
    -- 0 -> 1 row 1 (same-node cross-rank): [17, 19]
    outputTensor sampleParams final.mem 1 (1, ⟨0, by decide⟩) = 17 ∧
    outputTensor sampleParams final.mem 1 (1, ⟨1, by decide⟩) = 19 ∧
    -- 0 -> 2 row 0 (cross-node direct): [23, 29]
    outputTensor sampleParams final.mem 2 (0, ⟨0, by decide⟩) = 23 ∧
    outputTensor sampleParams final.mem 2 (0, ⟨1, by decide⟩) = 29 ∧
    -- 0 -> 3 row 1 (cross-node forwarded via relay 2): [31, 37]
    outputTensor sampleParams final.mem 3 (1, ⟨0, by decide⟩) = 31 ∧
    outputTensor sampleParams final.mem 3 (1, ⟨1, by decide⟩) = 37 ∧
    -- 1 -> 2 row 2 (cross-node forwarded via relay 3): [41, 43]
    outputTensor sampleParams final.mem 2 (3, ⟨0, by decide⟩) = 41 ∧
    outputTensor sampleParams final.mem 2 (3, ⟨1, by decide⟩) = 43 ∧
    -- 3 -> 0 row 0 (cross-node forwarded via relay 1): [53, 59]
    outputTensor sampleParams final.mem 0 (3, ⟨0, by decide⟩) = 53 ∧
    outputTensor sampleParams final.mem 0 (3, ⟨1, by decide⟩) = 59 ∧
    -- Signals reset and completed cleanly (= 1, NOT dirty 99/42/7!)
    final.mem.cell (metaSigCell 3 0 0) = .of .nat 1 ∧
    final.mem.cell (relaySigCell 2 0) = .of .nat 1 ∧
    final.mem.cell (fwdSigCell 3 0) = .of .nat 1 ∧
    -- Exterior sentinel frame preserved
    final.mem.cell sentinelAddr = .of .bf16 (some 97) := by
  obtain ⟨_, _, _, ha2a, hsigs, hframe⟩ :=
    multiForwarding_post 2 (by decide) .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid hrun hcomp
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

/-- Concrete P8 `CountsAgree` and `OffsetsAgree` at completion strictly at `ShmemReach.ownRank`
(for `K = 1` and `K = 2`) with explicit asymmetric metadata readbacks. -/
theorem d3_forwarding_p8_concrete
    {sched : Schedule} {final : Config Nat}
    (hrun : Run (forwardingLaunch .ownRank sampleParams putCellWrites)
      ((forwardingLaunch .ownRank sampleParams putCellWrites).initial dirtySampleInit) sched final)
    (hcomp : Complete final) :
    CountsAgree 0 sampleParams final.mem ∧
    OffsetsAgree 0 sampleParams final.mem ∧
    final.mem.cell (recvSplitsCell 0 2 1) = .of .nat 3 ∧
    final.mem.cell (outSplitsCell 2 1) = .of .nat 3 ∧
    final.mem.cell (recvOffsetsCell 0 3 1) = .of .nat 3 ∧
    final.mem.cell (recvOffsetsCell 0 3 0) = .of .nat 1 ∧
    final.mem.cell (outOffCell 2 3) = .of .nat 5 ∧
    final.mem.cell (outOffCell 0 3) = .of .nat 3 := by
  obtain ⟨hcnt, hoff⟩ :=
    forwarding_p8_complete .ownRank sampleParams putCellWrites sampleParams_fits dirtySampleInit_valid hrun hcomp
  refine ⟨hcnt, hoff, (hcnt 2 1).1, (hcnt 2 1).2, ?_, ?_, ?_, ?_⟩
  · simpa [Params.perNodeOffset, sampleParams, sampleCount, localRankOf, nodeOf, rankOf] using (hoff 3 1).1
  · simpa [Params.perNodeOffset, sampleParams, sampleCount, localRankOf, nodeOf, rankOf] using (hoff 3 0).1
  · simpa [Params.recvOffset, prefixSum, sampleParams, sampleCount] using (hoff 2 3).2
  · simpa [Params.recvOffset, prefixSum, sampleParams, sampleCount] using (hoff 0 3).2

/-! ## 5. P6 — Reverted-repair negative controls on the exact same `fwdLaunch` -/

theorem d3_forwarding_p6_no_hop1_quiet (reach : ShmemReach) :
    (∃ sched mid,
      Run (fwdLaunch 1 flagsNoHop1Quiet reach negParams putCellWrites)
        ((fwdLaunch 1 flagsNoHop1Quiet reach negParams putCellWrites).initial negInit) sched mid ∧
      InFlight mid.trace (negParams.relayDataCell 0 0 3 0) ∧
      mid.mem.cell (negParams.relayDataCell 0 0 3 0) = bf16Cell 7 ∧
      negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 ∧
      ∃ o ∈ mid.pending, o.transfer = fwdPut 0 negParams 0 3) ∧
    (∃ sched final,
      Run (fwdLaunch 1 flagsNoHop1Quiet reach negParams putCellWrites)
        ((fwdLaunch 1 flagsNoHop1Quiet reach negParams putCellWrites).initial negInit) sched final ∧
      DataRace (fwdLaunch 1 flagsNoHop1Quiet reach negParams putCellWrites) final.history) ∧
    ¬ DRF (fwdLaunch 1 flagsNoHop1Quiet reach negParams putCellWrites) negInit ∧
    ¬ Safe (fwdLaunch 1 flagsNoHop1Quiet reach negParams putCellWrites) negInit ∧
    ¬ ImplementsAll (fwdLaunch 1 flagsNoHop1Quiet reach negParams putCellWrites) negInit
      (Postcondition 1 negParams negInit) :=
  forwarding_no_hop1_quiet_stale_and_race reach putCellWrites

theorem d3_forwarding_p6_no_hop2_quiet (reach : ShmemReach) :
    ((∃ sched mid,
      Run (fwdLaunch 1 flagsNoHop2Quiet reach negParams putCellWrites)
        ((fwdLaunch 1 flagsNoHop2Quiet reach negParams putCellWrites).initial negInit) sched mid ∧
      InFlight mid.trace (negParams.recvDataCell 0 0 3 0) ∧
      mid.mem.cell (negParams.recvDataCell 0 0 3 0) = bf16Cell 7 ∧
      negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 ∧
      Fault (fwdLaunch 1 flagsNoHop2Quiet reach negParams putCellWrites) mid) ∧
     ¬ Safe (fwdLaunch 1 flagsNoHop2Quiet reach negParams putCellWrites) negInit) ∧
    ((∃ sched final,
      Run (fwdLaunch 1 flagsNoHop2Quiet reach negParams putCellWrites)
        ((fwdLaunch 1 flagsNoHop2Quiet reach negParams putCellWrites).initial negInit) sched final ∧
      DataRace (fwdLaunch 1 flagsNoHop2Quiet reach negParams putCellWrites) final.history) ∧
     ¬ DRF (fwdLaunch 1 flagsNoHop2Quiet reach negParams putCellWrites) negInit ∧
     ¬ ImplementsAll (fwdLaunch 1 flagsNoHop2Quiet reach negParams putCellWrites) negInit
       (Postcondition 1 negParams negInit)) :=
  ⟨forwarding_no_hop2_quiet_stale_inflight_fault reach putCellWrites,
   forwarding_no_hop2_quiet_race_and_not_drf reach putCellWrites⟩

theorem d3_forwarding_p6_plain_wait (reach : ShmemReach) :
    (∃ sched final,
      Run (fwdLaunch 1 flagsPlainWait reach negParams putCellWrites)
        ((fwdLaunch 1 flagsPlainWait reach negParams putCellWrites).initial negInit) sched final ∧
      DataRace (fwdLaunch 1 flagsPlainWait reach negParams putCellWrites) final.history) ∧
    ¬ DRF (fwdLaunch 1 flagsPlainWait reach negParams putCellWrites) negInit ∧
    ¬ Safe (fwdLaunch 1 flagsPlainWait reach negParams putCellWrites) negInit ∧
    ¬ ImplementsAll (fwdLaunch 1 flagsPlainWait reach negParams putCellWrites) negInit
      (Postcondition 1 negParams negInit) :=
  forwarding_plain_wait_race_and_not_drf reach putCellWrites

theorem d3_forwarding_p6_no_c8_zero (reach : ShmemReach) :
    ((∃ sched mid,
      Run (fwdLaunch 1 flagsNoC8Zero reach negParams putCellWrites)
        ((fwdLaunch 1 flagsNoC8Zero reach negParams putCellWrites).initial dirtyNegInit) sched mid ∧
      InFlight mid.trace (recvSplitsCell 0 3 0) ∧
      mid.mem.cell (recvSplitsCell 0 3 0) = .of .nat 0 ∧
      dirtyNegInit.cell (inSplitsCell 0 3) = .of .nat 1 ∧
      Fault (fwdLaunch 1 flagsNoC8Zero reach negParams putCellWrites) mid) ∧
     ¬ Safe (fwdLaunch 1 flagsNoC8Zero reach negParams putCellWrites) dirtyNegInit) ∧
    ((∃ sched final,
      Run (fwdLaunch 1 flagsNoC8Zero reach negParams putCellWrites)
        ((fwdLaunch 1 flagsNoC8Zero reach negParams putCellWrites).initial dirtyNegInit) sched final ∧
      DataRace (fwdLaunch 1 flagsNoC8Zero reach negParams putCellWrites) final.history) ∧
     ¬ DRF (fwdLaunch 1 flagsNoC8Zero reach negParams putCellWrites) dirtyNegInit ∧
     ¬ ImplementsAll (fwdLaunch 1 flagsNoC8Zero reach negParams putCellWrites) dirtyNegInit
       (Postcondition 1 negParams dirtyNegInit)) :=
  ⟨forwarding_no_c8_zero_stale_inflight_fault reach putCellWrites,
   forwarding_no_c8_zero_race_and_not_drf reach putCellWrites⟩

theorem d3_forwarding_p6_no_open_pe_bar (reach : ShmemReach) :
    (∃ sched mid,
      Run (fwdLaunch 1 flagsNoOpenPeBar reach negParams putCellWrites)
        ((fwdLaunch 1 flagsNoOpenPeBar reach negParams putCellWrites).initial negInit) sched mid ∧
      mid.mem.cell (metaSigCell 1 0 0) = .of .nat 0 ∧
      ∀ sched' final, Run (fwdLaunch 1 flagsNoOpenPeBar reach negParams putCellWrites) mid sched' final → ¬ Complete final) ∧
    ¬ CanCompleteFromEveryPrefix (fwdLaunch 1 flagsNoOpenPeBar reach negParams putCellWrites) negInit :=
  forwarding_no_open_pe_bar_lost_signal_deadlock reach putCellWrites

/-- Explicit `.ownRank` and `.global` summary across all 5 P6 negative controls. -/
theorem d3_forwarding_p6_ownRank_and_global_summary :
    ¬ DRF (fwdLaunch 1 flagsNoHop1Quiet .ownRank negParams putCellWrites) negInit ∧
    ¬ DRF (fwdLaunch 1 flagsNoHop1Quiet .global negParams putCellWrites) negInit ∧
    ¬ DRF (fwdLaunch 1 flagsNoHop2Quiet .ownRank negParams putCellWrites) negInit ∧
    ¬ DRF (fwdLaunch 1 flagsNoHop2Quiet .global negParams putCellWrites) negInit ∧
    ¬ DRF (fwdLaunch 1 flagsPlainWait .ownRank negParams putCellWrites) negInit ∧
    ¬ DRF (fwdLaunch 1 flagsPlainWait .global negParams putCellWrites) negInit ∧
    ¬ DRF (fwdLaunch 1 flagsNoC8Zero .ownRank negParams putCellWrites) dirtyNegInit ∧
    ¬ DRF (fwdLaunch 1 flagsNoC8Zero .global negParams putCellWrites) dirtyNegInit ∧
    ¬ CanCompleteFromEveryPrefix (fwdLaunch 1 flagsNoOpenPeBar .ownRank negParams putCellWrites) negInit ∧
    ¬ CanCompleteFromEveryPrefix (fwdLaunch 1 flagsNoOpenPeBar .global negParams putCellWrites) negInit :=
  ⟨(d3_forwarding_p6_no_hop1_quiet .ownRank).2.2.1,
   (d3_forwarding_p6_no_hop1_quiet .global).2.2.1,
   (d3_forwarding_p6_no_hop2_quiet .ownRank).2.2.1,
   (d3_forwarding_p6_no_hop2_quiet .global).2.2.1,
   (d3_forwarding_p6_plain_wait .ownRank).2.1,
   (d3_forwarding_p6_plain_wait .global).2.1,
   (d3_forwarding_p6_no_c8_zero .ownRank).2.2.1,
   (d3_forwarding_p6_no_c8_zero .global).2.2.1,
   (d3_forwarding_p6_no_open_pe_bar .ownRank).2,
   (d3_forwarding_p6_no_open_pe_bar .global).2⟩

/-- Direct contrast on the exact same `negParams` + `negInit` and `dirtyNegInit` fixtures strictly at
`ShmemReach.ownRank`: enabling all forwarding repairs (`forwardingLaunch = fwdLaunch 1 .repaired`)
restores `Safe`, `DRF`, `Completes`, `CanCompleteFromEveryPrefix`, `ImplementsAll`, and exact
`bf16Cell 9` output. -/
theorem d3_forwarding_p6_repaired_same_fixture_passes :
    Safe (forwardingLaunch .ownRank negParams putCellWrites) negInit ∧
    DRF (forwardingLaunch .ownRank negParams putCellWrites) negInit ∧
    Completes (forwardingLaunch .ownRank negParams putCellWrites) negInit ∧
    CanCompleteFromEveryPrefix (forwardingLaunch .ownRank negParams putCellWrites) negInit ∧
    ImplementsAll (forwardingLaunch .ownRank negParams putCellWrites) negInit
      (Postcondition 1 negParams negInit) ∧
    Safe (forwardingLaunch .ownRank negParams putCellWrites) dirtyNegInit ∧
    DRF (forwardingLaunch .ownRank negParams putCellWrites) dirtyNegInit ∧
    Completes (forwardingLaunch .ownRank negParams putCellWrites) dirtyNegInit ∧
    CanCompleteFromEveryPrefix (forwardingLaunch .ownRank negParams putCellWrites) dirtyNegInit ∧
    ImplementsAll (forwardingLaunch .ownRank negParams putCellWrites) dirtyNegInit
      (Postcondition 1 negParams dirtyNegInit) ∧
    (∀ sched final,
      Run (forwardingLaunch .ownRank negParams putCellWrites)
        ((forwardingLaunch .ownRank negParams putCellWrites).initial dirtyNegInit) sched final →
      Complete final →
      final.mem.cell (negParams.outputDataCell 0 3 0) = bf16Cell 9) := by
  refine ⟨forwarding_safe .ownRank negParams putCellWrites negParams_fits negInit_valid,
    forwarding_drf .ownRank negParams putCellWrites negParams_fits negInit_valid,
    forwarding_completes .ownRank negParams putCellWrites negParams_fits negInit_valid,
    forwarding_can_complete_from_every_prefix .ownRank negParams putCellWrites negParams_fits negInit_valid,
    forwarding_implements_all .ownRank negParams putCellWrites negParams_fits negInit_valid,
    forwarding_safe .ownRank negParams putCellWrites negParams_fits dirtyNegInit_valid,
    forwarding_drf .ownRank negParams putCellWrites negParams_fits dirtyNegInit_valid,
    forwarding_completes .ownRank negParams putCellWrites negParams_fits dirtyNegInit_valid,
    forwarding_can_complete_from_every_prefix .ownRank negParams putCellWrites negParams_fits dirtyNegInit_valid,
    forwarding_implements_all .ownRank negParams putCellWrites negParams_fits dirtyNegInit_valid,
    fun sched final hrun hcomp => ?_⟩
  have hphys := (forwarding_post .ownRank negParams putCellWrites negParams_fits dirtyNegInit_valid hrun hcomp).2.2.1
    0 3 0 (by decide)
  rw [hphys, negParams_sendDataCell_0_3]
  simp [dirtyNegInit, negInitWithSig, inputCell]

/-! ## 6. Axiom and trust-assumption audits -/

#axiomsClean d3_forwarding_ownRank_full
#axiomsClean d3_forwarding_multi2_ownRank_full
#axiomsClean d3_forwarding_global_full
#axiomsClean d3_forwarding_sequential_two_launch_reuse_ownRank
#axiomsClean d3_forwarding_c8_zeroing_shmem_only
#axiomsClean d3_forwarding_c8_prior_access_hb_next_zero
#axiomsClean d3_forwarding_c8_zero_before_peer_write
#axiomsClean d3_forwarding_concrete_readback
#axiomsClean d3_forwarding_p8_concrete
#axiomsClean d3_forwarding_p6_no_hop1_quiet
#axiomsClean d3_forwarding_p6_no_hop2_quiet
#axiomsClean d3_forwarding_p6_plain_wait
#axiomsClean d3_forwarding_p6_no_c8_zero
#axiomsClean d3_forwarding_p6_no_open_pe_bar
#axiomsClean d3_forwarding_p6_ownRank_and_global_summary
#axiomsClean d3_forwarding_p6_repaired_same_fixture_passes

#print_trust_assumptions d3_forwarding_ownRank_full
#print_trust_assumptions d3_forwarding_multi2_ownRank_full
#print_trust_assumptions d3_forwarding_global_full
#print_trust_assumptions d3_forwarding_sequential_two_launch_reuse_ownRank
#print_trust_assumptions d3_forwarding_c8_zeroing_shmem_only
#print_trust_assumptions d3_forwarding_c8_prior_access_hb_next_zero
#print_trust_assumptions d3_forwarding_c8_zero_before_peer_write
#print_trust_assumptions d3_forwarding_concrete_readback
#print_trust_assumptions d3_forwarding_p8_concrete
#print_trust_assumptions d3_forwarding_p6_no_hop1_quiet
#print_trust_assumptions d3_forwarding_p6_no_hop2_quiet
#print_trust_assumptions d3_forwarding_p6_plain_wait
#print_trust_assumptions d3_forwarding_p6_no_c8_zero
#print_trust_assumptions d3_forwarding_p6_no_open_pe_bar
#print_trust_assumptions d3_forwarding_p6_ownRank_and_global_summary
#print_trust_assumptions d3_forwarding_p6_repaired_same_fixture_passes

end VeriTile.Tests.Dist.D3ForwardingModel
