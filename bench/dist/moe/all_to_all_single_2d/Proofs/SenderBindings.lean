import bench.dist.moe.all_to_all_single_2d.Proofs.Sender
import Mathlib.Data.List.Sort

/-! D1:62 (#1472). The compiled loop binds each physical CTA's destinations
in increasing order, including the empty list when pid ≥ W. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout
open private natBindings iterationBindings natReg from VeriTile.Dist.Frontend.TritonDist.Segments

private theorem progression {W sms pid : Nat} (act : pid < sms) :
    (List.range ((W - pid + sms - 1) / sms)).map (fun i => pid + i * sms) =
      (Grid.targets W sms pid).map Fin.val := by
  have pos : 0 < sms := by omega
  have bound (i : Nat) : i < (W - pid + sms - 1) / sms ↔ pid + i * sms < W := by
    rw [Nat.lt_div_iff_mul_lt pos]
    omega
  apply List.Pairwise.eq_of_mem_iff (r := (· < ·))
  · apply List.pairwise_map.mpr
    exact List.pairwise_lt_range.imp (fun lt =>
      Nat.add_lt_add_left (Nat.mul_lt_mul_of_pos_right lt pos) pid)
  · exact List.pairwise_map.mpr ((List.sortedLT_finRange W).pairwise.filter _)
  · intro d
    constructor
    · intro mem
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp mem
      let target : Fin W := ⟨pid + i * sms, (bound i).mp (List.mem_range.mp hi)⟩
      refine List.mem_map.mpr ⟨target, ?_, rfl⟩
      exact (Grid.mem_targets target ⟨pid,act⟩).mpr ⟨i, by simp [target, Nat.mul_comm]⟩
    · intro mem
      obtain ⟨target, hit, rfl⟩ := List.mem_map.mp mem
      obtain ⟨i, eq⟩ := (Grid.mem_targets target ⟨pid,act⟩).mp hit
      have val : pid + i * sms = target.val := by rw [Nat.mul_comm, eq]
      refine List.mem_map.mpr ⟨i, List.mem_range.mpr ((bound i).mpr ?_), val⟩
      rw [val]
      exact target.isLt

/-- Equality of the actual statement lists, preserving order and multiplicity. -/
theorem tgt_bindings {W sms pid : Nat} (act : pid < sms) :
    natBindings "tgt_rank" pid W sms =
      (Grid.targets W sms pid).map (fun d => .assign .nat [] "tgt_rank" (.constNat d.val)) := by
  have eq := congrArg (List.map (fun n => Stmt.assign .nat [] "tgt_rank" (.constNat n)))
    (progression (W := W) act)
  simpa only [natBindings, if_neg (show sms ≠ 0 by omega), List.map_map, Function.comp_def] using eq

/-- Use the three bound registers read by the frontend. This premise is
about the state after the initial code segment. -/
theorem iteration_targets {W sms pid : Nat} {st : BlockState} {first last stride : RegName}
    (act : pid < sms) (start : st.regs .nat [] first = some (Tile.scalar pid))
    (stop : st.regs .nat [] last = some (Tile.scalar W))
    (step : st.regs .nat [] stride = some (Tile.scalar sms)) :
    iterationBindings st "tgt_rank" (.natRange first last stride) =
      some ((Grid.targets W sms pid).map (fun d => .assign .nat [] "tgt_rank" (.constNat d.val))) := by
  rw [← tgt_bindings act]
  simp only [iterationBindings, natReg, start, stop, step]
  change (do guard (sms ≠ 0); pure (natBindings "tgt_rank" pid W sms) : Option (List Stmt)) = _
  unfold guard
  rw [if_pos (show sms ≠ 0 by omega)]
  rfl

/-- The D1 sender actually uses these control registers and the natural
range constructor. The loop index is the register written by the bindings. -/
theorem compiled_bounds (rank W M H elemSize : Nat) :
    ∃ init code site,
      (all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
        rank W M H elemSize).nodes =
      [.code init, .loop "tgt_rank" (.natRange "__triton_dist_control_8_start"
        "__triton_dist_control_8_stop" "__triton_dist_control_8_step") [.code code, .site site]] :=
  ⟨_, _, _, rfl⟩

#axiomsClean progression
/--
info: Trust assumptions used by progression:
  none
-/
#guard_msgs in
#print_trust_assumptions progression

#axiomsClean tgt_bindings
/--
info: Trust assumptions used by tgt_bindings:
  none
-/
#guard_msgs in
#print_trust_assumptions tgt_bindings

#axiomsClean iteration_targets
/--
info: Trust assumptions used by iteration_targets:
  none
-/
#guard_msgs in
#print_trust_assumptions iteration_targets

#axiomsClean compiled_bounds
/--
info: Trust assumptions used by compiled_bounds:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_bounds

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
