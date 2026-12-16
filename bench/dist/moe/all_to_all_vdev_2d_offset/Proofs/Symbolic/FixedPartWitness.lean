import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.LaunchModel

/-! # D2 (#1812). A witness for the precondition at any rank count. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPartWitness
open VeriTile.Dist VeriTile.Triton LaunchModel
variable {W : Nat}

theorem d2Pre_sat (P : Params W) (σ : DistState) : ∃ init, D2Pre P init := by
  refine ⟨{ σ with cell := fun q => match q.space with
    | .global s => if q.region = "in_splits" then MemCell.of .nat (P.inSplits s q.offset)
        else if q.region = "in_offset" then MemCell.of .nat (P.inOff s q.offset) else MemCell.of .nat 0
    | _ => MemCell.of .nat 0 }, ?_, ?_, ?_⟩
  · intro s j; constructor <;> simp [ReadsNat]
  · intro s j; simp [ReadsNat]
  · intro r j; simp [ReadsNat]

#axiomsClean d2Pre_sat
/--
info: Trust assumptions used by d2Pre_sat:
  none
-/
#guard_msgs in
#print_trust_assumptions d2Pre_sat

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPartWitness
