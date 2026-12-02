import bench.dist.tutorials.T02.Correct
import VeriTile.Dist.Judgment
namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton

/-- Probe A: the launch as written in #910 is NOT a `SoundLaunch` for two ranks:
`program a` ignores `a`, so at the (unreachable) pc `some j` of a foreign agent
it emits an event whose actor is not within that agent. -/
theorem launch_not_sound (w : CellWrites) (s0 : DistState) : ¬ SoundLaunch (launch 2 1 w) := by
  intro sound
  let j : Job 2 := ⟨0,1,by decide⟩
  have g := (sound.groups (.rank 1) (some j) s0 (j.emission 1) [] (fun _ => none) rfl).2
    (j.emission 1) (by simp)
  revert g
  decide

theorem sourceLaunch_not_sound (w : CellWrites) (s0 : DistState) : ¬ SoundLaunch (sourceLaunch 2 1 w) := by
  rw [sourceLaunch_eq]; exact launch_not_sound w s0

#print axioms launch_not_sound
#print axioms sourceLaunch_not_sound

-- instances the reviewer said were probed (not committed)
example (w : CellWrites) (s : DistState) (x : RankTensor 0 (Fin 3 × Unit)) : Inputs x s := fun r => r.elim0
example (w : CellWrites) (s : DistState) (x : RankTensor 0 (Fin 3 × Unit)) : Result x s := fun r => r.elim0
example (w : CellWrites) (s : DistState) (x : RankTensor 5 (Fin 0 × Unit)) : Result x s := fun _ _ i => i.elim0
-- n = 1: Result is exactly Inputs (no transfer)
example (s : DistState) (x : RankTensor 1 (Fin 3 × Unit)) (h : Inputs x s) : Result x s := by
  apply result_of_cells; intro dst src i
  have : dst = src := Subsingleton.elim _ _
  subst this; exact h dst i
end VeriTile.Bench.T02.RouteB
