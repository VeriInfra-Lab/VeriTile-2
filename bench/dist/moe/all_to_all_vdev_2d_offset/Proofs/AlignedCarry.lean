import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRow

/-! D2 #1530. Exactly the five fields required by the compiled
output suffix. The second scan can overwrite its own temporaries. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile.Triton
open AlignedExec (reg)

def carried (b : Bool) (r : RegFile) :=
  (r .nat [] (reg b "lane_id"), r .int [] (reg b "valid_len"),
   r .int [] (reg b "warp_task_id"), r .int [] (reg b "tile_start_flat"),
   r .int [] (reg b "prefix_target"))

structure OutputRegs (width : Nat) (w i : Fin 32) (v : Int) (s : BlockState) : Prop where
  lane : s.regs .nat [] (reg Bool.false "lane_id") = some (Tile.scalar i.val)
  len : s.regs .int [] (reg Bool.false "valid_len") = some (Tile.scalar (width : Int))
  task : s.regs .int [] (reg Bool.false "warp_task_id") = some (Tile.scalar (w.val : Int))
  base : s.regs .int [] (reg Bool.false "tile_start_flat") =
    some (Tile.scalar ((w.val * width : Nat) : Int))
  target : s.regs .int [] (reg Bool.false "prefix_target") = some (Tile.scalar v)

theorem OutputRegs.of_carried {width : Nat} {w i : Fin 32} {v : Int} {s t : BlockState}
    (h : OutputRegs width w i v s) (same : carried Bool.false t.regs = carried Bool.false s.regs) :
    OutputRegs width w i v t := by
  simp only [carried, Prod.mk.injEq] at same
  obtain ⟨a,b,c,d,e⟩ := same
  exact ⟨a.trans h.lane,b.trans h.len,c.trans h.task,d.trans h.base,e.trans h.target⟩

#axiomsClean OutputRegs.of_carried
/--
info: Trust assumptions used by OutputRegs.of_carried:
  none
-/
#guard_msgs in
#print_trust_assumptions OutputRegs.of_carried

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
