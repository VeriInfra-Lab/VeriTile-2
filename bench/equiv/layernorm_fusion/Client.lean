import bench.equiv.layernorm_fusion.Equiv

/-! Public client for #250. The endpoints use the actual LayerNorm definitions
so a change of source, region wiring, ε or BF16 observation cannot silently
change both the client and the theorem. -/

namespace VeriTile.Bench.Equiv.LayerNormFusion.Client
open VeriTile Triton VeriTile.Equiv
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels

example (R : RoundingModel) (s : BlockState) :
    GridEquiv R (twoPassLayerNormKernel "x" "γ" "β" "y" 2 3 3).toAlgKernel
      (fusedLayerNormKernel "x" "γ" "β" "y" 2 3 3).toAlgKernel
      (.grid ⟨[2]⟩) (.grid ⟨[2]⟩) s
      (fun m (i : GridIndex (rows 2)) (j : Fin 2) => m "y" (i.toPids 0 * 3 + j.val)) :=
  (layernorm_grid R 2 (by decide : 0 < 2) (by decide) (by decide : 2 ≤ 3) 3 s).2.2

example (online : Bool) :
    BlocksIndependent .triv (algorithm online 2 3 3) fixture (.grid (rows 2)) ∧
    AllOrdersSucceed .triv (algorithm online 2 3 3) (.grid (rows 2)) fixture :=
  let h := layernorm_grid .triv 2 (by decide : 0 < 2) (by decide) (by decide : 2 ≤ 3) 3 fixture
  ⟨h.1 online, h.2.1 online⟩

example (online : Bool) :
    ∃ f, runPartition .triv (algorithm online 2 3 3) (BlockOrder.canonical (rows 2)) fixture =
      some f ∧ f.mem "y" 0 = bf 2 ∧ f.mem "y" 1 = bf 7 ∧ f.mem "y" 2 = MemCell.real 9 ∧
      f.mem "y" 3 = bf 4 ∧ f.mem "y" 4 = bf 3 := by
  obtain ⟨f, h, v, padding⟩ := fixture_readback online (BlockOrder.canonical (rows 2))
  exact ⟨f, h, v 0 0, v 0 1, padding, v 1 0, v 1 1⟩

example :
    ¬ GridEquiv .triv (twoPassLayerNormKernel "x" "γ" "β" "y" 2 3 3).toAlgKernel
      (fusedLayerNormKernel "x" "γ" "β" "y" 2 3 0).toAlgKernel
      (.grid ⟨[2]⟩) (.grid ⟨[2]⟩) fixture (observe 2 2 3) :=
  missing_epsilon

end VeriTile.Bench.Equiv.LayerNormFusion.Client
