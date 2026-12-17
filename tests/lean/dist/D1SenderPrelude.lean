import bench.dist.moe.all_to_all_single_2d.Proofs.SenderPrelude

/-! #1472. Read the actual sender entry's prefix register and bindings.
An extra physical CTA terminates with an empty transfer list. The final
control overflows at the last split, although both inputs fit i32. -/
namespace VeriTile.Tests.D1SenderPrelude
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout Sender
open private fastCode_eq from bench.dist.moe.all_to_all_single_2d.Proofs.Sender

set_option maxRecDepth 32000
set_option maxHeartbeats 3200000

private def five : Params :=
  ⟨5, 7, 2, fun _ d => if d.val = 2 then 0 else d.val + 2⟩

private def bindTarget (i : Nat) := Stmt.assign .nat [] "tgt_rank" (.constNat i)

theorem alternating :
    ∃ out, entry five (1 : Fin 5) 2 0 = some (out, [bindTarget 0, bindTarget 2, bindTarget 4]) ∧
      out.regs .int [5] "input_splits_cumsum" =
        some (Tile.vec (fun d => ([2,5,5,10,16] : List Int)[d.val]!)) := by
  obtain ⟨out, run, sums⟩ := entry_result five (1 : Fin 5) 2 0 (by decide) (by decide)
  refine ⟨out,run,?_⟩
  refine sums.trans ?_
  apply congrArg some
  apply Tile.ext
  rintro ⟨i,_⟩
  fin_cases i <;> rfl

theorem odd :
    ∃ out, entry five (1 : Fin 5) 2 1 = some (out, [bindTarget 1, bindTarget 3]) ∧
      out.regs .int [5] "input_splits_cumsum" = some (cumulative five (1 : Fin 5)) :=
  entry_result five (1 : Fin 5) 2 1 (by decide) (by decide)

theorem idle : lower five (1 : Fin 5) 7 6 = some [] :=
  lower_idle five (1 : Fin 5) 7 6 (by decide) (by decide) (by decide)

private def edge (extra : Nat) : Params :=
  ⟨2, 2^31-1, 1, fun _ d => if d.val = 0 then 2^31-1 else extra⟩

private noncomputable def lastSum (k : Nat) : Option Int := do
  let (st,_) ← entry (edge k) (0 : Fin 2) 1 0
  let t ← st.regs .int [2] "input_splits_cumsum"
  return t.data (1, PUnit.unit)

theorem limit : lastSum 0 = some 2147483647 := by
  unfold lastSum entry
  rw [← fastCode_eq (fastCode_eq (fastCode_eq rfl))]
  rfl'

theorem wraps : lastSum 1 = some (-2147483648) := by
  unfold lastSum entry
  rw [← fastCode_eq (fastCode_eq (fastCode_eq rfl))]
  rfl'

#axiomsClean alternating
/--
info: Trust assumptions used by alternating:
  none
-/
#guard_msgs in
#print_trust_assumptions alternating

#axiomsClean odd
/--
info: Trust assumptions used by odd:
  none
-/
#guard_msgs in
#print_trust_assumptions odd

#axiomsClean idle
/--
info: Trust assumptions used by idle:
  none
-/
#guard_msgs in
#print_trust_assumptions idle

#axiomsClean limit
/--
info: Trust assumptions used by limit:
  none
-/
#guard_msgs in
#print_trust_assumptions limit

#axiomsClean wraps
/--
info: Trust assumptions used by wraps:
  none
-/
#guard_msgs in
#print_trust_assumptions wraps

end VeriTile.Tests.D1SenderPrelude
