import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadHeadline
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D2 (#1507): per-thread SIMT exchange model

Uses only public exports (no `open private`) of
[PerThreadHeadline.lean](../../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/PerThreadHeadline.lean).
Lifts the collapsed-thread modeling assumption for the SIMT exchange and both K11 regions by
representing each SIMT thread as its own agent (`.thread ⟨r, [0]⟩ 0 t` for `t < T`, `2 ≤ T`) with
concurrent per-thread K11 flags (no serial K11 order assumed), `T`-thread CTA barriers, A14
entry/exit handoff words, and disjoint strided exchange writes. The scan step `cta0Last` remains
`Collapsed.scanSeg` (the compiled warp-tiled scan is proved separately in `ScanLanes.lean`, #1468),
and lifting the signed `"threads collapsed"` label waits for an owner signature:

- `structural_all`: `(perThreadComp T hT P).Structural` for every `2 ≤ T` and `P`.
- `behaves_all`: `(perThreadComp T hT P).Behaves P reach w` for every `2 ≤ T`, `P`, `reach`, `w`.
- `headline_all`: `Headline P (perThreadComp T hT P) reach w` (unchanged statement from
  `LaunchModel.lean`).
- `p1_t2_witness` and `p1_t4_witness`: concrete non-vacuous completed race-free witnesses on `P1`
  at `T = 2` and `T = 4`.
- `p2_t4_real`: real nonzero data movement on `P2` at `T = 4` (`recv_data[1][18]` moves from `0`
  to `126`, and `source_offset[1][3]` reads `18` after writeback).
- `neg_noExitJoin`: must-fail negative control showing dropping CTA 0's post-Exchange `ctaExit`
  wait refutes `Meta.Behaves`.
- `neg_noK11Wait`: must-fail negative control showing dropping K11 #2's consumption wait refutes
  `Meta.Behaves`.
-/

namespace VeriTile.Tests.D2PerThread

open VeriTile.Dist
open VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Collapsed
open VeriTile.Bench.AllToAllVdev2DOffset.PerThreadModel
open VeriTile.Bench.AllToAllVdev2DOffset.PerThreadBehaves
open VeriTile.Bench.AllToAllVdev2DOffset.PerThreadHeadline

theorem structural_all (T : Nat) (hT : 2 ≤ T) (P : Params) :
    (perThreadComp T hT P).Structural :=
  perThread_structural T hT P

theorem behaves_all (T : Nat) (hT : 2 ≤ T) (P : Params) (reach : ShmemReach) (w : CellWrites) :
    (perThreadComp T hT P).Behaves P reach w :=
  perThread_behaves T hT P reach w

theorem headline_all (T : Nat) (hT : 2 ≤ T) (P : Params) (reach : ShmemReach) (w : CellWrites) :
    Headline P (perThreadComp T hT P) reach w :=
  perThread_headline T hT P reach w

/-- Two experts per rank, unequal splits, nonzero offsets, `rank_in_row = true`. -/
def P2 : Params := ⟨2, Bool.true, fun s j => s + 2 * j + 1, fun s j => 10 * s + 3 * j⟩

noncomputable def σ₀ : DistState := DistState.single default

theorem p1_t2_witness (w : CellWrites) :
    ∃ init sched final, D2Pre P1 init ∧
      Run (d2Launch P1 (perThreadComp 2 (le_refl 2) P1) .global w)
        ((d2Launch P1 (perThreadComp 2 (le_refl 2) P1) .global w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (d2Launch P1 (perThreadComp 2 (le_refl 2) P1) .global w) final.history ∧
      Postcondition P1 init final :=
  perThread_p1_t2_headline .global w σ₀

theorem p1_t4_witness (w : CellWrites) :
    ∃ init sched final, D2Pre P1 init ∧
      Run (d2Launch P1 (perThreadComp 4 (by decide) P1) .global w)
        ((d2Launch P1 (perThreadComp 4 (by decide) P1) .global w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (d2Launch P1 (perThreadComp 4 (by decide) P1) .global w) final.history ∧
      Postcondition P1 init final :=
  perThread_p1_t4_headline .global w σ₀

/-- Initial state with distinct nonzero send rows (`send_data[s][i] = 100·s + i + 7`) and zero
`recv_data`. -/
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

/-- Real nonzero data movement on `P2` at `T = 4`: rank 1's task 3 lands at `recv_data[1][18]`,
which moves from `0` to `126` (`send_data[1][19]`), and `source_offset[1][3]` reads `18`. -/
theorem p2_t4_real (w : CellWrites) :
    ∃ sched final,
      Run (d2Launch P2 (perThreadComp 4 (by decide) P2) .global w)
        ((d2Launch P2 (perThreadComp 4 (by decide) P2) .global w).initial (initX P2 σ₀))
        sched final ∧
      Complete final ∧
      ¬ DataRace (d2Launch P2 (perThreadComp 4 (by decide) P2) .global w) final.history ∧
      (initX P2 σ₀).cell (recvCell 1 18) = MemCell.of .nat 0 ∧
      final.mem.cell (recvCell 1 18) = MemCell.of .nat 126 ∧
      ReadsNat final.mem (srcOffCell 1 3) 18 := by
  obtain ⟨⟨-, hpost⟩, ⟨sched, final, hr, hc, hdrf⟩, -, -⟩ :=
    headline_all 4 (by decide) P2 .global w _ (initX_pre P2 σ₀)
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
  exact ⟨sched, final, hr, hc, hdrf, by simp [initX, recvCell],
    by simpa [initX, sendCell] using hrow, hsrc⟩

theorem neg_noExitJoin (reach : ShmemReach) (w : CellWrites) :
    ¬ (perThreadCompNoExitJoin 2 (le_refl 2) P_rir).Behaves P_rir reach w :=
  noExitJoin_not_behaves reach w

theorem neg_noK11Wait (reach : ShmemReach) (w : CellWrites) :
    ¬ (perThreadCompNoK11Wait 2 (le_refl 2) P1).Behaves P1 reach w :=
  noK11Wait_not_behaves reach w

#axiomsClean structural_all
#axiomsClean behaves_all
#axiomsClean headline_all
#axiomsClean p1_t2_witness
#axiomsClean p1_t4_witness
#axiomsClean p2_t4_real
#axiomsClean neg_noExitJoin
#axiomsClean neg_noK11Wait

#print_trust_assumptions structural_all
#print_trust_assumptions behaves_all
#print_trust_assumptions headline_all
#print_trust_assumptions p1_t2_witness
#print_trust_assumptions p1_t4_witness
#print_trust_assumptions p2_t4_real
#print_trust_assumptions neg_noExitJoin
#print_trust_assumptions neg_noK11Wait

end VeriTile.Tests.D2PerThread
