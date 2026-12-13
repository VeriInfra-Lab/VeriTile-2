import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.CollapsedK11Refutation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D2 (#1510): concrete refutation of `Meta.Behaves.before` without K11 #2 waits

Uses only public exports (no `open private`) of
[CollapsedK11Refutation.lean](../../../bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/CollapsedK11Refutation.lean).

- `mutant_structural`: dropping K11 #2's consumption waits (`compNoK11Wait`) still satisfies
  `Meta.Structural` and produces a `SoundLaunch`.
- `mutant_before_fails`: for every `P : Params` with `0 < P.E`, `reach`, and `w`, an explicit
  35-step reachable run from a `D2Pre` state has rank 1's `exchSeg P 1` plainly store to a rank-0
  `out_splits` cell at `i` strictly after rank 0's first grid arrival at `j` (`j < i`), so `HB`
  fails (`¬ HB ... f.history p i j`).
- `mutant_not_behaves`: `compNoK11Wait P` fails `Meta.Behaves` for every `P`, `reach`, and `w`.
- `p1_before_fails`, `p1_not_behaves`: concrete instances on `Collapsed.P1` and `ShmemReach.global`.
-/

namespace VeriTile.Tests.D2K11Refutation

open VeriTile.Dist
open VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.FixedPart
open VeriTile.Bench.AllToAllVdev2DOffset.Collapsed
open VeriTile.Bench.AllToAllVdev2DOffset.CollapsedK11Refutation

theorem mutant_structural (P : Params) (reach : ShmemReach) (w : CellWrites) :
    (compNoK11Wait P).Structural ∧ SoundLaunch (d2Launch P (compNoK11Wait P) reach w) :=
  ⟨compNoK11Wait_structural P, d2_sound P (compNoK11Wait P) (compNoK11Wait_structural P).sound reach w⟩

theorem mutant_before_fails (P : Params) (hE : 0 < P.E) (reach : ShmemReach) (w : CellWrites) :
    ∃ init sched f i o p j,
      D2Pre P init ∧ sched.length = 35 ∧
      Run (d2Launch P (compNoK11Wait P) reach w)
        ((d2Launch P (compNoK11Wait P) reach w).initial init) sched f ∧
      f.history[i]? = some o ∧ CompOcc f.history i ∧
      o.access p .store .plain ∧ p.space = .global 0 ∧ p.region = ("out_splits" : RegionName) ∧
      FirstArrival f.history 0 j ∧ j < i ∧
      ¬ HB (d2Launch P (compNoK11Wait P) reach w) f.history p i j :=
  compNoK11Wait_before_fails P hE reach w

theorem mutant_not_behaves (P : Params) (reach : ShmemReach) (w : CellWrites) :
    ¬ (compNoK11Wait P).Behaves P reach w :=
  compNoK11Wait_not_behaves P reach w

theorem p1_before_fails (w : CellWrites) :
    ∃ init sched f i o p j,
      D2Pre P1 init ∧ sched.length = 35 ∧
      Run (d2Launch P1 (compNoK11Wait P1) .global w)
        ((d2Launch P1 (compNoK11Wait P1) .global w).initial init) sched f ∧
      f.history[i]? = some o ∧ CompOcc f.history i ∧
      o.access p .store .plain ∧ p.space = .global 0 ∧ p.region = ("out_splits" : RegionName) ∧
      FirstArrival f.history 0 j ∧ j < i ∧
      ¬ HB (d2Launch P1 (compNoK11Wait P1) .global w) f.history p i j :=
  p1_noK11Wait_before_fails w

theorem p1_not_behaves (w : CellWrites) :
    ¬ (compNoK11Wait P1).Behaves P1 .global w :=
  p1_noK11Wait_not_behaves w

#axiomsClean mutant_structural
#print_trust_assumptions mutant_structural
#axiomsClean mutant_before_fails
#print_trust_assumptions mutant_before_fails
#axiomsClean mutant_not_behaves
#print_trust_assumptions mutant_not_behaves
#axiomsClean p1_before_fails
#print_trust_assumptions p1_before_fails
#axiomsClean p1_not_behaves
#print_trust_assumptions p1_not_behaves

end VeriTile.Tests.D2K11Refutation
