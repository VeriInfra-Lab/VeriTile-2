import VeriTile.Dist.FiniteRuns
import bench.dist.tutorials.T06.Proofs.FullHostDRF

/-! #1786. A uniform step bound for both four-rank T06 full-host schedules.
This is a loose ceiling in the model, with no hardware timing claim. -/

namespace VeriTile.Bench.T06.FullHost
open VeriTile.Dist
open private allRoles remRoles rem ExtraInv extraInv_init extraInv_step rem_step_lt
  from bench.dist.tutorials.T06.Proofs.FullHostDRF

private theorem groups_le (r : Role) : (roleGroups r).length ≤ 8 := by
  cases r with
  | k11 r e t =>
    simp only [roleGroups, k11BodyGroups]
    split <;> simp
  | _ => simp [roleGroups]

private theorem roles_le (s : Config Nat) : remRoles s ≤ 1040 * 17 := by
  have bound (rs : List Role) (base : Nat) :
      rs.foldl (fun acc r => acc + (2 * (roleGroups r).length + 1 - stageOf s r)) base ≤
        base + rs.length * 17 := by
    induction rs generalizing base with
    | nil => simp
    | cons r rs ih =>
      rw [List.foldl_cons, List.length_cons]
      apply le_trans (ih _)
      have := groups_le r
      omega
  have size : allRoles.length = 1040 := by
    simp [allRoles, List.length_flatMap, List.map_const']
  simpa only [Nat.zero_add, size] using bound allRoles 0

/-- Four roles per rank and two rounds of 128 lanes per rank.
At most eight firing groups per role and one terminal segment yield
17 agent steps per role. The decreasing measure also pays for deliveries. -/
theorem run_length_le (tma : Bool) (x : LocalReduction.Inputs) (w : CellWrites) (ambient : DistState)
    {cs f} (run : Run (launch tma w) ((launch tma w).initial (setup x ambient)) cs f) :
    cs.length ≤ 35360 := by
  let I := fun (s : Config Nat) (n : Nat) => ExtraInv tma x w s ∧ n = rem s
  refine le_trans (run.length_le_of_decreasing I ?_ ⟨extraInv_init tma x w ambient, rfl⟩) ?_
  · rintro s n c t ⟨inv, rfl⟩ st
    exact ⟨_, rem_step_lt inv st, extraInv_step inv st, rfl⟩
  · simpa only [rem, Launch.initial, List.length_nil, Nat.add_zero] using
      Nat.mul_le_mul_left 2 (roles_le ((launch tma w).initial (setup x ambient)))

#axiomsClean groups_le
#print_trust_assumptions groups_le
#axiomsClean roles_le
#print_trust_assumptions roles_le
#axiomsClean run_length_le
#print_trust_assumptions run_length_le

end VeriTile.Bench.T06.FullHost
