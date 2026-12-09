import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.8 (#102), first part: the reordering lemma, the `order`/`stage` schedule, the
negative example and `T.annotate_layout` erasure. -/
namespace TileLangEraseTests
open Lean VeriTile.TileLang VeriTile.TileLang.Erase

-- The schedule of the negative example: each read runs one key earlier than its write.
#guard pipelineSteps 2 2 [0, 1] [1, 0] == [(0, 1), (0, 0), (1, 1), (1, 0)]
#guard serialSteps 2 2 == [(0, 0), (0, 1), (1, 0), (1, 1)]
-- A three-stage copy/compute split (`stage = [0, 0, 1]`) runs iteration `i + 1`'s loads
-- before iteration `i`'s compute.
#guard pipelineSteps 2 3 [0, 1, 2] [0, 0, 1] ==
  [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)]

/-- Non-vacuous witness for `runSteps_eq_of_perm`: steps that add to a counter commute, so a
reordering that swaps them keeps the result. -/
example : runSteps (fun (a s : Nat) => s + a) [1, 2, 3] 0 =
    runSteps (fun (a s : Nat) => s + a) [3, 1, 2] 0 :=
  runSteps_eq_of_perm _ (by decide) (fun _ _ _ _ s => Nat.add_right_comm s _ _) 0

/-- `T.annotate_layout` leaves; `T.use_swizzle` and the other calls stay. -/
private def layoutCall : TileOpCall := ⟨`T.annotate_layout, []⟩
private def swizzleCall : TileOpCall := ⟨`T.use_swizzle, []⟩
private def gemmCall : TileOpCall := ⟨`T.gemm, []⟩
#guard eraseAnnotateLayout [layoutCall, gemmCall, swizzleCall, layoutCall] == [gemmCall, swizzleCall]

#axiomsClean runSteps_eq_of_perm
#axiomsClean pipelineSteps_perm
#axiomsClean pipelineSteps_sorted
#axiomsClean pipelineSteps_identity
#axiomsClean pipelineSteps_eq_serial
#axiomsClean pipelineSteps_writeRead
#axiomsClean writeRead_pipelined_ne_serial
#axiomsClean eraseAnnotateLayout_runSteps
#print_trust_assumptions runSteps_eq_of_perm
#print_trust_assumptions pipelineSteps_eq_serial
#print_trust_assumptions writeRead_pipelined_ne_serial
#print_trust_assumptions eraseAnnotateLayout_runSteps

end TileLangEraseTests
