import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FinalMemory
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D2 (#184), step 4: `Headline` for the collapsed component

Uses only public exports (no `open private`) of
[FinalMemory.lean](../../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/FinalMemory.lean).
Threads collapsed (owner decision 2026-12-11, list 4, item 7, option (a′)): no refinement
theorem to a per-thread model, and K11's serial order is assumed (#1507).

- `headline_all`: `Headline P (comp P) reach w` for every `P`, `reach` and `w`, unchanged
  statement from `LaunchModel.lean`.
- `completed_run`: from `Headline`, every `P` has a `D2Pre` state with a completed race-free run
  whose final memory meets the `Postcondition`.
- `p1_completed_run`, `p2_completed_run`: concrete instances. `P1` (one expert per rank, every
  split `1`, every offset `0`) and `P2` (two experts per rank, unequal splits, nonzero offsets,
  `rank_in_row`), with `reach = .global`.
- `p2_readback`: on the `P2` run, a receive cell holds the send cell the routing names, and the
  tables hold the `Params` values (`out_splits`, then `source_offset` after the writeback equal to
  `local_split_offset`). Its initial state is `d2Pre_sat`'s, where `send_data` is also `0`.
- `p2_real`: from a state with distinct nonzero send rows (`send_data[s][i] = 100·s + i + 7`) and
  zero `recv_data` (`initX`, which meets `D2Pre`: `initX_pre`), `recv_data[1][18]` goes from `0`
  to `126` and `source_offset[1][3]` reads `18` after the writeback.
-/

namespace VeriTile.Tests.D2Headline

open VeriTile.Dist
open VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Collapsed
open VeriTile.Bench.AllToAllVdev2DOffset.FinalMemory

theorem headline_all (P : Params) (reach : ShmemReach) (w : CellWrites) :
    Headline P (comp P) reach w :=
  headline P reach w

/-- A completed run that meets the `Postcondition`, from `Headline` alone. -/
theorem completed_run (P : Params) (reach : ShmemReach) (w : CellWrites) (σ : DistState) :
    ∃ init sched final, D2Pre P init ∧
      Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched final ∧
      Complete final ∧ ¬ DataRace (d2Launch P (comp P) reach w) final.history ∧
      Postcondition P init final := by
  obtain ⟨init, h⟩ := FixedPartWitness.d2Pre_sat P σ
  obtain ⟨⟨-, hpost⟩, ⟨sched, final, hr, hc, hd⟩, -, -⟩ := headline_all P reach w init h
  exact ⟨init, sched, final, h, hr, hc, hd, hpost sched final hr hc⟩

/-- Two experts per rank, unequal splits, nonzero offsets, `rank_in_row`. -/
def P2 : Params := ⟨2, Bool.true, fun s j => s + 2 * j + 1, fun s j => 10 * s + 3 * j⟩

noncomputable def σ₀ : DistState := DistState.single default

theorem p1_completed_run (w : CellWrites) :
    ∃ init sched final, D2Pre P1 init ∧
      Run (d2Launch P1 (comp P1) .global w) ((d2Launch P1 (comp P1) .global w).initial init) sched final ∧
      Complete final ∧ ¬ DataRace (d2Launch P1 (comp P1) .global w) final.history ∧
      Postcondition P1 init final :=
  completed_run P1 .global w σ₀

theorem p2_completed_run (w : CellWrites) :
    ∃ init sched final, D2Pre P2 init ∧
      Run (d2Launch P2 (comp P2) .global w) ((d2Launch P2 (comp P2) .global w).initial init) sched final ∧
      Complete final ∧ ¬ DataRace (d2Launch P2 (comp P2) .global w) final.history ∧
      Postcondition P2 init final :=
  completed_run P2 .global w σ₀

/-- Readback on the `P2` run: rank 1's task 3 (the last one) is delivered row by row, and its
table cells hold the `Params` values. -/
theorem p2_readback (w : CellWrites) :
    ∃ init sched final, D2Pre P2 init ∧
      Run (d2Launch P2 (comp P2) .global w) ((d2Launch P2 (comp P2) .global w).initial init) sched final ∧
      Complete final ∧
      (∀ i < P2.route.outSplits P2.inSplits 1 3,
        final.mem.cell (recvCell 1 (P2.localOff 1 3 + i)) =
          init.cell (sendCell (P2.route.taskPeer 3) (P2.route.srcOff P2.inOff 1 3 + i))) ∧
      ReadsNat final.mem (outSplitsCell 1 3) (P2.route.outSplits P2.inSplits 1 3) ∧
      ReadsNat final.mem (srcOffCell 1 3) (P2.localOff 1 3) ∧
      ReadsNat final.mem (localOffCell 1 3) (P2.localOff 1 3) := by
  obtain ⟨init, sched, final, h, hr, hc, -, hdel, -, htab, -⟩ := p2_completed_run w
  have h3 : 3 < P2.nsplits := by decide
  exact ⟨init, sched, final, h, hr, hc, hdel 1 3 h3, (htab 1 3 h3).1, (htab 1 3 h3).2.1,
    (htab 1 3 h3).2.2⟩

/-- `d2Pre_sat`'s state with distinct nonzero send rows: `send_data[s][i] = 100·s + i + 7`;
`recv_data` is `0`. -/
noncomputable def initX (P : Params) (σ : DistState) : DistState :=
  { σ with cell := fun q => match q.space with
    | .global s => if q.region = "in_splits" then MemCell.of .nat (P.inSplits s q.offset)
        else if q.region = "in_offset" then MemCell.of .nat (P.inOff s q.offset)
        else if q.region = "send_data" then MemCell.of .nat (100 * s + q.offset + 7)
        else MemCell.of .nat 0
    | _ => MemCell.of .nat 0 }

theorem initX_pre (P : Params) (σ : DistState) : D2Pre P (initX P σ) := by
  refine ⟨?_, ?_, ?_⟩
  · intro s j; constructor <;> simp [ReadsNat, initX]
  · intro s j; simp [ReadsNat, initX]
  · intro r j; simp [ReadsNat, initX]

/-- Real data movement on `P2`: rank 1's task 3 lands at `recv_data[1][18]`, which goes from `0`
to `126` (`send_data[1][19]`), and `source_offset[1][3]` reads `18` after the writeback. -/
theorem p2_real (w : CellWrites) :
    ∃ sched final,
      Run (d2Launch P2 (comp P2) .global w) ((d2Launch P2 (comp P2) .global w).initial (initX P2 σ₀))
        sched final ∧
      Complete final ∧
      (initX P2 σ₀).cell (recvCell 1 18) = MemCell.of .nat 0 ∧
      final.mem.cell (recvCell 1 18) = MemCell.of .nat 126 ∧
      ReadsNat final.mem (srcOffCell 1 3) 18 := by
  obtain ⟨⟨-, hpost⟩, ⟨sched, final, hr, hc, -⟩, -, -⟩ := headline_all P2 .global w _ (initX_pre P2 σ₀)
  obtain ⟨hdel, -, htab, -⟩ := hpost sched final hr hc
  have h18 : P2.localOff 1 3 = 18 := by decide
  have hp : P2.route.taskPeer 3 = 1 := by decide
  have hs : P2.route.srcOff P2.inOff 1 3 = 19 := by decide
  have h3 : 3 < P2.nsplits := by decide
  have hrow : final.mem.cell (recvCell 1 (P2.localOff 1 3 + 0)) =
      (initX P2 σ₀).cell (sendCell (P2.route.taskPeer 3) (P2.route.srcOff P2.inOff 1 3 + 0)) :=
    hdel 1 3 h3 0 (by decide)
  rw [h18, hp, hs] at hrow
  have hsrc : ReadsNat final.mem (srcOffCell 1 3) (P2.localOff 1 3) := (htab 1 3 h3).2.1
  rw [h18] at hsrc
  exact ⟨sched, final, hr, hc, by simp [initX, recvCell], by simpa [initX, sendCell] using hrow, hsrc⟩

#axiomsClean headline_all
#axiomsClean completed_run
#axiomsClean p1_completed_run
#axiomsClean p2_completed_run
#axiomsClean p2_readback
#axiomsClean p2_real
#print_trust_assumptions headline_all
#print_trust_assumptions p2_readback
#print_trust_assumptions p2_real

end VeriTile.Tests.D2Headline
