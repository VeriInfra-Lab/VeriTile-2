import bench.dist.tutorials.T02.Correct
namespace VeriTile.Bench.T02.RouteB.Example
open VeriTile.Dist VeriTile.Triton
/-- the committed instance is not degenerate: the initial state is not the result -/
theorem initial_not_result : ¬ Result values initial := by
  intro h
  have z := h (1 : Fin 2) (0 : Fin 2) (0 : Fin 2)
  rw [allGather_apply] at z
  revert z
  norm_num [initial, payload, values, MemCell.of]
#print axioms initial_not_result
/-- s.numRanks is unconstrained: the theorem instantiates at n = 2 on a state that declares 7 ranks -/
example : Completes (sourceLaunch 2 2 writer) {initial with numRanks := 7} :=
  (correct writer {initial with numRanks := 7} values (by
    intro r i; exact initialized r i)).1
end VeriTile.Bench.T02.RouteB.Example
