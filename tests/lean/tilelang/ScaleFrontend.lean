import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Tests.TileScaleFrontend
open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Frontend.TritonDist VeriTile.TileLang.Scale.Comm

-- The public grammar does not yet accept these calls (#94 waits on an owner
-- answer about `syntacticCall`). This pin fails once that changes.
run_cmd
  for (body, expected) in [
      ("T.copy(X, Y)", Bool.true),
      ("T.get_rank()", Bool.false),
      ("T.get_num_ranks()", Bool.false),
      ("T.put_block(X, Y, 4, 1)", Bool.false),
      ("T.get_block(X, Y, 4, 1)", Bool.false),
      ("T.put_warp(X, Y, 4, 1)", Bool.false),
      ("T.get_warp(X, Y, 4, 1)", Bool.false),
      ("T.wait_eq(X[0], 1)", Bool.false),
      ("T.wait_ge(X[0], 1, 1, scope=\"gpu\", semantics=\"acquire\")", Bool.false),
      ("T.wait_ne(X[0], 1)", Bool.false),
      ("T.sync_blocks(X[0])", Bool.false),
      ("T.barrier_blocks(X[0])", Bool.false)] do
    let source := "tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {" ++
      body ++ "}; return X} }"
    unless (Parser.runParserCategory (← getEnv) `term source).isOk == expected do
      throwError "TileScale parser coverage changed: {body}"

private def p : Addr := ⟨.global 0, "flag", 3⟩
private def q : Addr := ⟨.global 1, "buf", 0⟩
private def args : Args := { issuer := .rank 0, cells := [], src := [p, q], dst := [q, p], word := p, value := 2 }

-- String forms at the API pin: case-insensitive, two scopes, two semantics.
example : waitMode "sys" "acquire" = some (.atomic .sys .acquire) := rfl
example : waitMode "GPU" "Acquire" = some (.atomic .gpu .acquire) := rfl
example : waitMode "Sys" "VOLATILE" = some .plain := rfl
example : waitMode "cta" "acquire" = none := rfl
example : waitMode "sys" "relaxed" = none := rfl
example : waitMode "sys" "release" = none := rfl
example : lowerWait .eq "gpu" "volatile" args = some (.events [.wait (.word p) .eq 2 .plain]) := rfl
example : lowerWait .lt "sys" "acquire" args = some (.events [.wait (.word p) .lt 2 (.atomic .sys .acquire)]) := rfl
example : lowerWait .ge "warp" "acquire" args = none := rfl

-- Witnesses: two lanes, and the sys/gpu acquire waits that match `dl.wait`.
example : Rows.TileScale.«put_block».instantiate args = some (.lanes
    [[.access .load p .plain, .access .store q .plain],
     [.access .load q .plain, .access .store p .plain]]) :=
  (copy_lane_eq_ld_st _ (by simp [copyRows]) args rfl).1
example : lowerWait .ge "SYS" "acquire" args =
    some (.events [.wait (.word p) .ge 2 (.atomic .sys .acquire)]) :=
  (wait_eq_dl (rel := .ge) (reading := .ge) rfl rfl args).1
example : lowerWait .eq "gpu" "ACQUIRE" args =
    some (.events [(DL.Wait.mk p 1 2 .gpu .acquire).event .eq 0]) :=
  (wait_eq_dl (rel := .eq) rfl rfl args).1
example : lowerWait .ne "sys" "acquire" args ≠
    some (.events [(DL.Wait.mk p 1 2 .sys .acquire).event .eq 0]) :=
  wait_other_no_dl rfl _ _ args _ _ _

#axiomsClean lowerWait_eq
#axiomsClean get_rank_eq_dl
#axiomsClean get_num_ranks_eq_dl
#axiomsClean copy_lane_eq_ld_st
#axiomsClean wait_eq_dl
#axiomsClean wait_other_no_dl
#print_trust_assumptions copy_lane_eq_ld_st
#print_trust_assumptions wait_eq_dl
#print_trust_assumptions wait_other_no_dl
end VeriTile.Tests.TileScaleFrontend
