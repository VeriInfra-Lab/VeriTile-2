import bench.dist.moe.all_to_all_single_2d.Proofs.StageOrdered
import bench.dist.moe.all_to_all_single_2d.Proofs.GridCopyFinish

/-! #1472. Staging reserves two role-specific entry points.
A ready cursor of the original grid never selects either entry. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist Layout SingleCall Grid
open private Issuing.plan issuing from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue
open private Sending.ready atIssue from bench.dist.moe.all_to_all_single_2d.Proofs.GridSenderPrefix

/-- At every reachable ready cursor of the base grid, prepending staging
preserves the segment and the continuation for any segment input. -/
theorem same_program {p : Params} {sms : Nat} {w : CellWrites} {m cs f}
    (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial m) cs f)
    {a : Agent} {pc : PC} (atPC : f.pc a = some (.ready pc)) :
    ((prepend p (Grid.launch p sms w)).program a).segment pc =
      ((Grid.launch p sms w).program a).segment pc ∧
    ∀ σ, ((prepend p (Grid.launch p sms w)).program a).next pc σ =
      ((Grid.launch p sms w).program a).next pc σ := by
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · have ne : pc ≠ .copyAcquire := by
      rw [Sending.ready (Issuing.plan (issuing run s i)) _ atPC]
      unfold atIssue
      split
      · split <;> simp
      · simp
    cases pc <;> simp [prepend, roleOf_send] at ne ⊢
  · simp [prepend, roleOf_mid]
  · obtain ⟨n, _, pos⟩ := copy_cursor run r
    rw [pos] at atPC
    unfold copyCursor at atPC
    split_ifs at atPC <;> cases atPC <;> simp [prepend, roleOf_copy]
  · simp [prepend, roleOf_trail]
  · simp [prepend, hn]

#axiomsClean same_program
/--
info: Trust assumptions used by same_program:
  none
-/
#guard_msgs in
#print_trust_assumptions same_program

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
