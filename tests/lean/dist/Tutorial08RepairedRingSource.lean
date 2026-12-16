import bench.dist.tutorials.T08.K21RepairedRing
import bench.dist.tutorials.T08.Proofs.RingHandoff
import tests.lean.dist.Tutorial08RingHandoff
import tests.lean.dist.FetchAddObservation

/-!
# Tutorial 08: Repaired Device Ring Per-CTA Correspondence Client (#1314)

Public client (zero `open private`) instantiating the `#1314` option (b) per-CTA
solo-execution correspondence theorems from `K21RepairedRing` across all four ranks
`r : Fin 4` alongside the existing signed model theorem
`RingHandoff.ring_gemm_reduce_scatter`:

- Verifies for every rank `r : Fin 4` that running `runCompiledBody` on the verbatim
  compiled `ring_reduce_scatter_fused_kernel` (`K21RepairedRing.compiledRingBody`,
  compiled from `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py`) alone
  from `ringBlockState` (resuming every wait group with `none` results, with memory
  changing only through this CTA's own stores) terminates cleanly after 15 cuts and
  emits `expectedCompiledEvents r`, whose projection modulo the 2 CTA-local
  `__syncthreads()` phase-barrier pairs (`isCtaPhaseBarrier r`) and the
  flat-to-segmented address bijection `toModelAddr` equals literally the 10-event
  sequence of `RingHandoffLaunch.ringProg r` (`ringProg_emits_ringProgEvents`).
- Verifies for every rank `r : Fin 4` and every non-final stage `h : Fin 3` that each
  compiled `putmem_signal_nbi_block` transfer maps via `mapTransferToModel` to
  `RingHandoffLaunch.ringTransfer r h`.
- Verifies for every rank `r : Fin 4` and every compute stage `k : Fin 3` (stages 1–3)
  that the inlined K21 loop statements extracted directly from `compiledRingBody.nodes`
  match `RingHandoffLaunch.ringK21Seg r k` in mapped read/write footprints, `a + b`
  outputs, and frame preservation.
- Pairs (`all_ranks_source_correspondence_and_gemm_rs`) two independent facts in one
  conjunction: (1) the per-CTA solo-execution correspondence check on `compiledRingBody`
  and (2) the existing signed model theorem `RingHandoff.ring_gemm_reduce_scatter` on
  `RingHandoffLaunch` (`launch putCellWrites concreteVals`, which runs `ringProg`, not
  `compiledRingBody`). There is no theorem about a launch whose ring agents run
  `compiledRingBody`.
- Checks `#axiomsClean` and `#print_trust_assumptions` (`none`) on all 4 client theorems.
-/

namespace VeriTile.Tests.T08RepairedRingSource

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff VeriTile.Bench.T08.K21RepairedRing
open VeriTile.Tests.T08RingHandoff
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section

/-- Flat initial block memory for rank `r` storing `inVals` in `"in"` and `redVals` in `"red"`. -/
def flatMem (inVals redVals : Fin 4 → Bool → ℝ) : RegionName → Nat → MemCell :=
  fun reg off =>
    if reg = "in" then
      if h : off / 2 < 4 then
        .of .bf16 (some (inVals ⟨off / 2, h⟩ (decide (off % 2 = 1))))
      else .of .nat 0
    else if reg = "red" then
      if h : off / 2 < 4 then
        .of .bf16 (some (redVals ⟨off / 2, h⟩ (decide (off % 2 = 1))))
      else .of .nat 0
    else .of .nat 0

private theorem flatMem_in (inVals redVals : Fin 4 → Bool → ℝ) (s : Fin 4) (q : Bool) :
    flatMem inVals redVals "in" (2 * s.val + colOff q) = .of .bf16 (some (inVals s q)) := by
  cases q <;> fin_cases s <;> rfl

private theorem flatMem_red (inVals redVals : Fin 4 → Bool → ℝ) (s : Fin 4) (q : Bool) :
    flatMem inVals redVals "red" (2 * s.val + colOff q) = .of .bf16 (some (redVals s q)) := by
  cases q <;> fin_cases s <;> rfl

/-- All 4 ranks' compiled `ring_reduce_scatter_fused_kernel` runs correspond to
`RingHandoffLaunch.ringProg r` (10 ring events modulo the 2 CTA-local `__syncthreads()`
phase-barrier pairs and `toModelAddr`, plus exact K21 stage sums). -/
theorem all_ranks_compiled_events_match_ringProg
    (inVals redVals : Fin 4 → Fin 4 → Bool → ℝ) (s : DistState) :
    ∀ r : Fin 4,
      (∃ sFinal,
        runCompiledBody (ringArgs r) compiledRingBody.start
          (ringBlockState r (flatMem (inVals r) (redVals r))) 16 =
          some (expectedCompiledEvents r, sFinal) ∧
        ((expectedCompiledEvents r).filter (fun e => !isCtaPhaseBarrier r e)).map mapEventToModel =
          ringProgEvents r ∧
        collectRingProgEvents r s (.ringWaitIn ⟨0, by decide⟩) 12 = some (ringProgEvents r) ∧
        (∀ q : Bool, sFinal.mem "out" (colOff q) = .of .bf16 (some (inVals r r q + redVals r r q)))) := by
  intro r
  obtain ⟨sFinal, hrun, hmap, _, _, hout⟩ :=
    compiled_run_corresponds_to_ringProg r (flatMem (inVals r) (redVals r)) (inVals r) (redVals r)
      (flatMem_in (inVals r) (redVals r)) (flatMem_red (inVals r) (redVals r))
  exact ⟨sFinal, hrun, hmap, ringProg_emits_ringProgEvents r s, hout⟩

/-- Every compiled `putmem_signal_nbi_block` transfer across all 4 ranks and all 3 forwarding
stages maps via `mapTransferToModel` to `RingHandoffLaunch.ringTransfer r h`. -/
theorem all_ranks_transfers_match_ringTransfer :
    ∀ (r : Fin 4) (h : Fin 3),
      mapTransferToModel (flatRingTransfer r h) = ringTransfer r h :=
  mapTransferToModel_flatRingTransfer

/-- Every compute stage (`k : Fin 3`, stages 1–3) extracted directly from `compiledRingBody.nodes`
matches `RingHandoffLaunch.ringK21Seg r k` in mapped footprint, outputs, and frame on all 4 ranks. -/
theorem all_ranks_compute_stages_match_ringK21Seg (r : Fin 4) (k : Fin 3) (σ : DistState)
    (a0 a1 b0 b1 : ℝ)
    (hpid : (σ.view (ring r)).regs .nat [] "pid" = some (Tile.scalar (0 : Nat)))
    (hnb : (σ.view (ring r)).regs .int [] "n_blocks" = some (Tile.scalar (1 : Int)))
    (hnp : (σ.view (ring r)).regs .nat [] "num_pid" = some (Tile.scalar (1 : Nat)))
    (hN : (σ.view (ring r)).regs .int [] "N" = some (Tile.scalar (2 : Int)))
    (hInPtr : (σ.view (ring r)).regs .ptr [] "in_seg_ptr" =
      some (Tile.scalar (⟨"in"⟩, 2 * (segOf r ⟨k.val + 1, by omega⟩).val)))
    (hRedPtr : (σ.view (ring r)).regs .ptr [] "red_seg_ptr" =
      some (Tile.scalar (⟨"red"⟩, 2 * (segOf r ⟨k.val + 1, by omega⟩).val)))
    (ha0 : σ.cell (flatInAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) = MemCell.of .bf16 (some a0))
    (ha1 : σ.cell (flatInAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true) = MemCell.of .bf16 (some a1))
    (hb0 : σ.cell (flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) = MemCell.of .bf16 (some b0))
    (hb1 : σ.cell (flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true) = MemCell.of .bf16 (some b1)) :
    let seg := segOf r ⟨k.val + 1, by omega⟩
    let isLast : Bool := decide (k.val = 2)
    let compiledSeg := Segment.ofStmts (ring r) (if isLast then k21OutStmts else k21InPlaceStmts)
    let dst0 := if isLast then outAddr r Bool.false else flatRedAddr r seg Bool.false
    let dst1 := if isLast then outAddr r Bool.true else flatRedAddr r seg Bool.true
    ∃ σ', compiledSeg.run σ = some σ' ∧
      toModelAddr '' compiledSeg.reads σ =
        {inAddr r seg Bool.false, inAddr r seg Bool.true,
         redAddr r seg Bool.false, redAddr r seg Bool.true} ∧
      toModelAddr '' compiledSeg.writes σ =
        (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r seg Bool.false, redAddr r seg Bool.true}) ∧
      σ'.cell dst0 = MemCell.of .bf16 (some (a0 + b0)) ∧
      σ'.cell dst1 = MemCell.of .bf16 (some (a1 + b1)) ∧
      (∀ p, p ≠ dst0 → p ≠ dst1 → σ'.cell p = σ.cell p) :=
  compiled_compute_matches_ringK21Seg r k σ a0 a1 b0 b1
    hpid hnb hnp hN hInPtr hRedPtr ha0 ha1 hb0 hb1

/-- Conjunction of two independent facts:
(1) for every rank `r : Fin 4`, a per-CTA solo-execution correspondence check
(`runCompiledBody` from `ringBlockState`, wait groups resumed with `none`, CTA-local
barrier pairs filtered out, flat addresses mapped via `toModelAddr`, plus transfer
mapping) matches `compiledRingBody` against `RingHandoffLaunch.ringProg r` and
`RingHandoffLaunch.ringTransfer r`; and
(2) the existing signed model theorem `RingHandoff.ring_gemm_reduce_scatter` on
`RingHandoffLaunch` (`launch putCellWrites concreteVals`, which runs `ringProg`, not
`compiledRingBody`) yields signed S7 `gemmReduceScatter concreteA concreteB` on all 4
ranks and both columns.
No theorem in this file or `K21RepairedRing` states anything about a launch whose ring
agents execute `compiledRingBody`. -/
theorem all_ranks_source_correspondence_and_gemm_rs :
    (∀ (r : Fin 4),
      (∃ sFinal,
        runCompiledBody (ringArgs r) compiledRingBody.start
          (ringBlockState r (flatMem (concreteVals r) (fun _ _ => 0))) 16 =
          some (expectedCompiledEvents r, sFinal) ∧
        ((expectedCompiledEvents r).filter (fun e => !isCtaPhaseBarrier r e)).map mapEventToModel =
          ringProgEvents r ∧
        collectRingProgEvents r cleanInit (.ringWaitIn ⟨0, by decide⟩) 12 = some (ringProgEvents r)) ∧
      (∀ h : Fin 3, mapTransferToModel (flatRingTransfer r h) = ringTransfer r h)) ∧
    (∀ sched final,
      Run (launch putCellWrites concreteVals) ((launch putCellWrites concreteVals).initial cleanInit) sched final →
      Complete final →
      (∀ r q, final.mem.cell (outAddr r q) =
        MemCell.of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') concreteA concreteB r
          (⟨0, by decide⟩, colFin q, PUnit.unit)))) ∧
      final.mem.cell neighborAddr = MemCell.of .nat 42) := by
  refine ⟨?_, ?_⟩
  · intro r
    obtain ⟨sFinal, hrun, hmap, hprog, _⟩ :=
      all_ranks_compiled_events_match_ringProg concreteVals (fun _ _ _ => 0) cleanInit r
    exact ⟨⟨sFinal, hrun, hmap, hprog⟩, mapTransferToModel_flatRingTransfer r⟩
  · intro sched final hrun hdone
    obtain ⟨hOut, hFrame⟩ :=
      ring_gemm_reduce_scatter putCellWrites concreteA concreteB cleanInit
        cleanInit_cleared cleanInit_k21Env hrun hdone
    refine ⟨fun r q => (hOut r q).1, ?_⟩
    rw [hFrame neighborAddr neighbor_not_written]; simp [cleanInit]

#axiomsClean all_ranks_compiled_events_match_ringProg
#axiomsClean all_ranks_transfers_match_ringTransfer
#axiomsClean all_ranks_compute_stages_match_ringK21Seg
#axiomsClean all_ranks_source_correspondence_and_gemm_rs

#print_trust_assumptions all_ranks_compiled_events_match_ringProg
#print_trust_assumptions all_ranks_transfers_match_ringTransfer
#print_trust_assumptions all_ranks_compute_stages_match_ringK21Seg
#print_trust_assumptions all_ranks_source_correspondence_and_gemm_rs

end

end VeriTile.Tests.T08RepairedRingSource
