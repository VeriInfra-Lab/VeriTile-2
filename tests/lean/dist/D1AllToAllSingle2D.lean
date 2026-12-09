import bench.dist.moe.all_to_all_single_2d.Contract
import tests.lean.dist.CurrentStreamOrder
import tests.lean.dist.FetchAddObservation
import Mathlib.Tactic.FinCases

/-! Public client for MoE D1 (`all_to_all_single_2d`, `#182`, `#1331`). Zero `open private`.

Exercises every public theorem of `bench.dist.moe.all_to_all_single_2d.Contract`:
1. **3-rank non-uniform single-call at `.ownRank` reach via signed §5.9 `HostBarrier`**
   (`W = 3, M = 4, H = 2`, `num_sm = W`, asymmetric split matrix with empty routes, diagonal
   self-route, and multi-row routes): `l.reach = .ownRank`, `SoundLaunch`, `DRF` (zero new
   `CountingEdge`s), `CanCompleteFromEveryPrefix`, `ImplementsAll`, signed §5.9
   `Call.RunAdmitted` for BOTH `midCall` (`D1:184`, `midProxy = .cta ⟨r, [1]⟩`, `.rendezvous 1`)
   and `trailCall` (`D1:204`, `trailProxy = .cta ⟨r, [2]⟩`, `.rendezvous 3`), concrete nonzero
   BF16 readbacks on `"output"`, signed S7 `AllToAllV`, exterior sentinel frame, and B3(b)
   trust reporting (`same_rank_current_stream_order` + `same_rank_stream_join_order`).
2. **2-rank consecutive two-call reuse with distinct split matrices** (model-level composition,
   M6 stand-in) (`W = 2, M = 3, H = 2`; Call 1 `[[1, 2], [3, 0]]`, Call 2 `[[2, 1], [0, 3]]`):
   concrete nonzero BF16 readbacks on BOTH Call-1 `"output1"` and Call-2 `"output2"`, reused
   `"recv_buf"` and `"send_buf"`, and exterior sentinel frame.
3. **Direct source correspondence**: compiled `Kernels.all_to_all_single_2d_kernel`
   `putmem_nbi_block` lowering for every route of the 3-rank geometry, `cp_from_recv_buf_inter`
   3×2 projection, and `IS_INTRA_NODE = False` skip of K11.
4. **§5.9 `HostBarrier` host-history admission & plans** at `W = 3` (0 stream joins,
   `TeamAdmitted` for both mid-call and trailing barriers, distinct `.rendezvous 1` / `.rendezvous 3`
   plans, unjoined-stream drop control).
5. **Both negative defect counterexamples** instantiated at `.global` reach with
   `putCellWrites`: missing mid-barrier (`DataRace` + stale `0 ≠ 20` violating S7 `AllToAllV`)
   and missing trailing barrier on two consecutive calls (pinned `all_to_all_single_2d.py`
   Finding 2: `DataRace` + Call-2 overwrite `40 ≠ 20` violating Call-1 S7 `AllToAllV`). -/

namespace VeriTile.Tests.D1AllToAllSingle2D
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ## 1. 3-rank non-uniform single-call client at `.ownRank` reach -/

private def counts3 : Fin 3 → Fin 3 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨0, _⟩, ⟨2, _⟩ => 0
  | ⟨1, _⟩, ⟨0, _⟩ => 0
  | ⟨1, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨2, _⟩ => 2
  | ⟨2, _⟩, ⟨0, _⟩ => 1
  | ⟨2, _⟩, ⟨1, _⟩ => 3
  | ⟨2, _⟩, ⟨2, _⟩ => 0

private abbrev p3 : SingleCallParams := ⟨3, 4, 2, counts3⟩

private theorem p3_cap : p3.FitsCapacity := by
  intro s d
  fin_cases s <;> fin_cases d <;> decide

private noncomputable def init3 : DistState :=
  { (DistState.single default) with
    numRanks := 3
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      -- PE0 row 1 (first row sent to PE1, offset 2..3): [17, 19]
      | .global 0, { name := "send_buf" }, 2 => .of .bf16 (some 17)
      | .global 0, { name := "send_buf" }, 3 => .of .bf16 (some 19)
      -- PE1 row 0 (self-route to PE1, offset 0..1): [41, 43]
      | .global 1, { name := "send_buf" }, 0 => .of .bf16 (some 41)
      | .global 1, { name := "send_buf" }, 1 => .of .bf16 (some 43)
      -- PE2 row 2 (second row sent to PE1, offset 4..5): [53, 59]
      | .global 2, { name := "send_buf" }, 4 => .of .bf16 (some 53)
      | .global 2, { name := "send_buf" }, 5 => .of .bf16 (some 59)
      -- Private B3(b) bookkeeping words for `midProxy r → copyAgent r` start at 0
      | .global _, { name := "D1.mid.stream" }, 0 => .of .nat 0
      -- Exterior sentinel region
      | .global 1, { name := "sentinel" }, 0 => .of .bf16 (some 97)
      | _, _, _ => .of .bf16 (some 7) }

private theorem init3_fresh : SingleCallFreshMidMarkers 3 init3 := by
  intro r; fin_cases r <;> rfl

/-- Full 3-rank non-uniform single-call client at `.ownRank` reach via signed §5.9
`HostBarrier`, checking `l.reach = .ownRank`, `SoundLaunch`, `DRF`, `CanCompleteFromEveryPrefix`,
`ImplementsAll`, proved `Call.RunAdmitted` for BOTH `midCall` (`D1:184`) and `trailCall`
(`D1:204`), concrete nonzero BF16 readbacks across sender 0 / self-route sender 1 / sender 2,
and exterior sentinel preservation. `#print_trust_assumptions` reports both B3(b) uses. -/
theorem single_call_3rank_ownRank_client
    (hOrder : ∀ r : Fin 3, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := SingleCallLaunch p3 putCellWrites
    l.reach = .ownRank ∧
    SoundLaunch l ∧
    DRF l init3 ∧
    CanCompleteFromEveryPrefix l init3 ∧
    ImplementsAll l init3 (SingleCallPost p3 init3) ∧
    ∃ cs f, Run l (l.initial init3) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
      (∀ r : Fin 3,
        (HostBarrier.midCall r.val 0).RunAdmitted (HostBarrier.midTeam 3 0)
          (HostBarrier.d1Issued 3) HostBarrier.midRound l f.history ∧
        (HostBarrier.trailCall r.val 0).RunAdmitted (HostBarrier.trailTeam 3 0)
          (HostBarrier.d1Issued 3) HostBarrier.trailRound l f.history) ∧
      tensor (W := 3) (H := 2) f.mem "output" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 17 ∧
      tensor (W := 3) (H := 2) f.mem "output" ⟨1, by decide⟩ (0, ⟨1, by decide⟩) = 19 ∧
      tensor (W := 3) (H := 2) f.mem "output" ⟨1, by decide⟩ (2, ⟨0, by decide⟩) = 41 ∧
      tensor (W := 3) (H := 2) f.mem "output" ⟨1, by decide⟩ (2, ⟨1, by decide⟩) = 43 ∧
      tensor (W := 3) (H := 2) f.mem "output" ⟨1, by decide⟩ (4, ⟨0, by decide⟩) = 53 ∧
      tensor (W := 3) (H := 2) f.mem "output" ⟨1, by decide⟩ (4, ⟨1, by decide⟩) = 59 ∧
      f.mem.cell ⟨.global 1, "sentinel", 0⟩ = .of .bf16 (some 97) := by
  obtain ⟨hReach, hSound, hDrf, _, hRunAdm, hEvery, hComp, hImpl⟩ :=
    single_call_correct p3 p3_cap (by decide) putCellWrites init3 init3_fresh hOrder
  obtain ⟨cs, f, hrun, hdone, hnoRace⟩ := hComp
  obtain ⟨hS7, _, _, _, hFrame⟩ := hImpl.2 cs f hrun hdone
  refine ⟨hReach, hSound, hDrf, hEvery, hImpl, cs, f, hrun, hdone, hnoRace,
    hRunAdm cs f hrun, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, p3, counts3,
      tensor, init3] using hS7 ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, p3, counts3,
      tensor, init3] using hS7 ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, p3, counts3,
      tensor, init3] using hS7 ⟨1, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, p3, counts3,
      tensor, init3] using hS7 ⟨1, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, p3, counts3,
      tensor, init3] using hS7 ⟨2, by decide⟩ ⟨1, by decide⟩ 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, p3, counts3,
      tensor, init3] using hS7 ⟨2, by decide⟩ ⟨1, by decide⟩ 1 (by decide) ⟨1, by decide⟩
  · have hsent := hFrame ⟨.global 1, "sentinel", 0⟩
      (fun _ _ _ _ h => by have := congrArg Addr.region h; simp [Params.recvCell, recvAddr] at this)
      (fun _ _ _ _ _ _ h => by have := congrArg Addr.region h; simp [outAddr] at this)
      (fun _ h => by have := congrArg Addr.region h; simp [HostBarrier.midMarker] at this)
    simpa [init3] using hsent

/-! ## 2. 2-rank consecutive two-call reuse client with distinct split matrices -/

private def c1_2 : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨1, _⟩, ⟨0, _⟩ => 3
  | ⟨1, _⟩, ⟨1, _⟩ => 0

private def c2_2 : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 2
  | ⟨0, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨0, _⟩ => 0
  | ⟨1, _⟩, ⟨1, _⟩ => 3

private abbrev tp2 : TwoCallParams := ⟨2, 3, 2, c1_2, c2_2⟩

private theorem tp2_cap1 : tp2.p1.FitsCapacity := by
  intro s d; fin_cases s <;> fin_cases d <;> decide

private theorem tp2_cap2 : tp2.p2.FitsCapacity := by
  intro s d; fin_cases s <;> fin_cases d <;> decide

private noncomputable def initTwo : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun addr =>
      match addr.space, addr.region, addr.offset with
      -- Call 1: PE0 row 1 (first row sent to PE1, offset 2..3): [11, 13]
      | .global 0, { name := "send_buf" }, 2 => .of .bf16 (some 11)
      | .global 0, { name := "send_buf" }, 3 => .of .bf16 (some 13)
      -- Call 1: PE1 row 2 (third row sent to PE0, offset 4..5): [23, 29]
      | .global 1, { name := "send_buf" }, 4 => .of .bf16 (some 23)
      | .global 1, { name := "send_buf" }, 5 => .of .bf16 (some 29)
      -- Call 2: PE0 row 2 (only row sent to PE1, offset 4..5): [61, 67]
      | .global 0, { name := "input2" }, 4 => .of .bf16 (some 61)
      | .global 0, { name := "input2" }, 5 => .of .bf16 (some 67)
      -- Call 2: PE1 row 1 (second self-route row to PE1, offset 2..3): [71, 73]
      | .global 1, { name := "input2" }, 2 => .of .bf16 (some 71)
      | .global 1, { name := "input2" }, 3 => .of .bf16 (some 73)
      -- Exterior sentinel
      | .global 0, { name := "sentinel" }, 0 => .of .bf16 (some 101)
      | _, _, _ => .of .bf16 (some 5) }

/-- Consecutive two-call reuse client with distinct Call-1 and Call-2 split matrices:
checks that BOTH `"output1"` (Call 1) and `"output2"` (Call 2) match their signed S7
`AllToAllV` values, shared `"recv_buf"` and `"send_buf"` reflect Call 2 after completion,
and the exterior sentinel is preserved. -/
theorem two_call_reuse_2rank_client :
    let l := TwoCallLaunch tp2 putCellWrites
    l.reach = .global ∧
    SoundLaunch l ∧
    DRF l initTwo ∧
    CanCompleteFromEveryPrefix l initTwo ∧
    ImplementsAll l initTwo (TwoCallPost tp2 initTwo) ∧
    ∃ cs f, Run l (l.initial initTwo) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
      -- Call 1 outputs preserved intact despite Call 2 overwriting recv_buf and send_buf
      tensor (W := 2) (H := 2) f.mem "output1" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 11 ∧
      tensor (W := 2) (H := 2) f.mem "output1" ⟨1, by decide⟩ (0, ⟨1, by decide⟩) = 13 ∧
      tensor (W := 2) (H := 2) f.mem "output1" ⟨0, by decide⟩ (3, ⟨0, by decide⟩) = 23 ∧
      tensor (W := 2) (H := 2) f.mem "output1" ⟨0, by decide⟩ (3, ⟨1, by decide⟩) = 29 ∧
      -- Call 2 outputs
      tensor (W := 2) (H := 2) f.mem "output2" ⟨1, by decide⟩ (0, ⟨0, by decide⟩) = 61 ∧
      tensor (W := 2) (H := 2) f.mem "output2" ⟨1, by decide⟩ (0, ⟨1, by decide⟩) = 67 ∧
      tensor (W := 2) (H := 2) f.mem "output2" ⟨1, by decide⟩ (2, ⟨0, by decide⟩) = 71 ∧
      tensor (W := 2) (H := 2) f.mem "output2" ⟨1, by decide⟩ (2, ⟨1, by decide⟩) = 73 ∧
      -- Reused buffers reflect Call 2 and exterior sentinel is untouched
      f.mem.cell (sendAddr (⟨0, by decide⟩ : Fin 2) 4) = .of .bf16 (some 61) ∧
      f.mem.cell ⟨.global 0, "sentinel", 0⟩ = .of .bf16 (some 101) := by
  obtain ⟨hReach, hSound, hDrf, _, hEvery, hComp, hImpl⟩ :=
    two_call_reuse_correct tp2 tp2_cap1 tp2_cap2 (by decide) putCellWrites initTwo
  obtain ⟨cs, f, hrun, hdone, hnoRace⟩ := hComp
  obtain ⟨hS7_1, hS7_2, _, _, _, _, hSend2, hFrame⟩ := hImpl.2 cs f hrun hdone
  refine ⟨hReach, hSound, hDrf, hEvery, hImpl, cs, f, hrun, hdone, hnoRace,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, tp2, c1_2,
      tensor, initTwo] using hS7_1 ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, tp2, c1_2,
      tensor, initTwo] using hS7_1 ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, tp2, c1_2,
      tensor, initTwo] using hS7_1 ⟨1, by decide⟩ ⟨0, by decide⟩ 2 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, tp2, c1_2,
      tensor, initTwo] using hS7_1 ⟨1, by decide⟩ ⟨0, by decide⟩ 2 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, tp2, c2_2,
      tensor, initTwo] using hS7_2 ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, tp2, c2_2,
      tensor, initTwo] using hS7_2 ⟨0, by decide⟩ ⟨1, by decide⟩ 0 (by decide) ⟨1, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, tp2, c2_2,
      tensor, initTwo] using hS7_2 ⟨1, by decide⟩ ⟨1, by decide⟩ 1 (by decide) ⟨0, by decide⟩
  · simpa [Params.compactLayout, Params.sendOffset, Params.recvOffset, prefixSum, tp2, c2_2,
      tensor, initTwo] using hS7_2 ⟨1, by decide⟩ ⟨1, by decide⟩ 1 (by decide) ⟨1, by decide⟩
  · have hs := hSend2 ⟨0, by decide⟩ 4 (by decide)
    simpa [initTwo, regAddr] using hs
  · have hsent := hFrame ⟨.global 0, "sentinel", 0⟩
      (fun _ _ _ h => by have := congrArg Addr.region h; simp [sendAddr] at this)
      (fun _ _ _ _ h => by have := congrArg Addr.region h; simp [Params.recvCell, recvAddr] at this)
      (fun _ _ _ _ h => by have := congrArg Addr.region h; simp [Params.recvCell, recvAddr] at this)
      (fun _ _ _ _ _ _ h => by have := congrArg Addr.region h; simp [regAddr] at this)
      (fun _ _ _ _ _ _ h => by have := congrArg Addr.region h; simp [regAddr] at this)
    simpa [initTwo] using hsent

/-! ## 3. Source correspondence & §5.9 `Call.TeamAdmitted` client -/

theorem source_and_host_barrier_client :
    (∀ s d : Fin 3,
      (SourceBridge.senderPutCall s.val p3.W p3.M p3.H 2).bind
        (Frontend.TritonDist.Shmem.Call.lower (SourceBridge.routeShmemContext p3 s d)) =
      some (.transfer ⟨rankAgent s, p3.putTransfer s d, Bool.false⟩)) ∧
    (SourceBridge.copyInter3x2.toAlgorithm?).isOk = Bool.true ∧
    SourceBridge.copyInter3x2.outputs = ["output"] ∧
    (HostBarrier.midCall 1 0).joins = [] ∧
    (HostBarrier.trailCall 1 0).joins = [] ∧
    (HostBarrier.midCall 1 0).TeamAdmitted (HostBarrier.midTeam 3 0) (HostBarrier.d1Issued 3) ∧
    (HostBarrier.trailCall 1 0).TeamAdmitted (HostBarrier.trailTeam 3 0) (HostBarrier.d1Issued 3) ∧
    VeriTile.Dist.HostBarrier.counter HostBarrier.midRound ≠
      VeriTile.Dist.HostBarrier.counter HostBarrier.trailRound ∧
    HostBarrier.action 1 "D1:180" ∉ (HostBarrier.midCall 1 1).covered ∧
    (HostBarrier.midTeam 3 1).flatMap (fun k => k.waits (HostBarrier.d1Issued 3)) = [] := by
  obtain ⟨hj1, hj2, hm, ht, _, _, hne, hunj1, hunj2⟩ := host_barrier_admitted 3 1 (by decide)
  obtain ⟨hproj, hout⟩ := copy_inter_3x2_verified
  exact ⟨fun s d => sender_put_from_source p3 s d, hproj, hout, hj1, hj2, hm, ht, hne, hunj1, hunj2⟩

/-! ## 4. Negative defect clients (at `.global` reach) -/

theorem missing_mid_barrier_global_client :
    (∃ cs f,
      Run (NoMidLaunch .global putCellWrites)
        ((NoMidLaunch .global putCellWrites).initial Negatives.negInit) cs f ∧
      Complete f ∧
      DataRace (NoMidLaunch .global putCellWrites) f.history ∧
      tensor (W := 2) (H := 1) f.mem "output" Negatives.r1 (0, ⟨0, by decide⟩) = 0 ∧
      ¬ AllToAllV Negatives.negParams.compactLayout
          (tensor (W := 2) (H := 1) Negatives.negInit "send_buf")
          (tensor (W := 2) (H := 1) f.mem "output")) ∧
    ¬ DRF (NoMidLaunch .global putCellWrites) Negatives.negInit :=
  missing_mid_barrier_defects .global putCellWrites

theorem missing_trailing_barrier_global_client :
    (∃ cs f,
      Run (NoTrailLaunch .global putCellWrites)
        ((NoTrailLaunch .global putCellWrites).initial Negatives.negInit) cs f ∧
      Complete f ∧
      DataRace (NoTrailLaunch .global putCellWrites) f.history ∧
      tensor (W := 2) (H := 1) f.mem "output1" Negatives.r1 (0, ⟨0, by decide⟩) = 40 ∧
      ¬ AllToAllV Negatives.negParams.compactLayout
          (tensor (W := 2) (H := 1) Negatives.negInit "send_buf")
          (tensor (W := 2) (H := 1) f.mem "output1")) ∧
    ¬ DRF (NoTrailLaunch .global putCellWrites) Negatives.negInit :=
  missing_trailing_barrier_defects .global putCellWrites

theorem midStreamUse_eq_d1BarrierToCopy (r : Nat) :
    HostBarrier.midStreamUse r =
      VeriTile.Tests.CurrentStreamOrder.d1BarrierToCopy r ⟨r, 0⟩ ⟨r, 0⟩ 2 3 :=
  rfl

theorem midStreamUse_checked (r : Nat) :
    VeriTile.Tests.CurrentStreamOrder.Checked (HostBarrier.midStreamUse r) := by
  rw [midStreamUse_eq_d1BarrierToCopy]
  exact VeriTile.Tests.CurrentStreamOrder.d1BarrierToCopy_checked r ⟨r, 0⟩ ⟨r, 0⟩ 2 3
    rfl rfl (by decide)

#axiomsClean single_call_3rank_ownRank_client
#axiomsClean two_call_reuse_2rank_client
#axiomsClean source_and_host_barrier_client
#axiomsClean missing_mid_barrier_global_client
#axiomsClean missing_trailing_barrier_global_client
#axiomsClean midStreamUse_eq_d1BarrierToCopy
#axiomsClean midStreamUse_checked
#print_trust_assumptions single_call_3rank_ownRank_client
#print_trust_assumptions two_call_reuse_2rank_client
#print_trust_assumptions source_and_host_barrier_client
#print_trust_assumptions missing_mid_barrier_global_client
#print_trust_assumptions missing_trailing_barrier_global_client
#print_trust_assumptions midStreamUse_checked

end VeriTile.Tests.D1AllToAllSingle2D
