import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Tests.TileScaleFrontend
open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Frontend.TritonDist VeriTile.TileLang.Scale.Comm

-- #94 (owner 2026-12-10, item 9.17 (a)): the public `tilescale { }` grammar accepts
-- these calls through the re-signed `syntacticCall`.
run_cmd
  for (body, expected) in [
      ("T.copy(X, Y)", Bool.true),
      ("T.get_rank()", Bool.true),
      ("T.get_num_ranks()", Bool.true),
      ("T.put_block(X, Y, 4, 1)", Bool.true),
      ("T.get_block(X, Y, 4, 1)", Bool.true),
      ("T.put_warp(X, Y, 4, 1)", Bool.true),
      ("T.get_warp(X, Y, 4, 1)", Bool.true),
      ("T.wait_eq(X[0], 1)", Bool.true),
      ("T.wait_ge(X[0], 1, 1, scope=\"gpu\", semantics=\"acquire\")", Bool.true),
      ("T.wait_ne(X[0], 1)", Bool.true),
      ("T.sync_blocks(X[0])", Bool.true),
      ("T.barrier_blocks(X[0])", Bool.true),
      ("T.wait_le(X[0], 1)", Bool.true),
      ("T.wait_gt(X[0], 1)", Bool.true),
      ("T.wait_lt(X[0], 1)", Bool.true),
      ("T.warp_any(X[0])", Bool.true),
      ("T.ld(X[0], scope=\"sys\", sem=\"acquire\")", Bool.true),
      ("T.st(X[0], 1, scope=\"sys\", sem=\"release\")", Bool.true),
      ("T.multimem_ld_reduce(X[0], op=T.MultimemReduceOp.ADD)", Bool.true),
      ("T.multimem_st(X[0], Y[0])", Bool.true),
      ("T.unregistered_scale_name(X)", Bool.false)] do
    let source := "tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {" ++
      body ++ "}; return X} }"
    unless (Parser.runParserCategory (← getEnv) `term source).isOk == expected do
      throwError "TileScale parser coverage changed: {body}"

-- Every `T.` name of the K22–K28 kernel bodies (TileScale 9ba8a605,
-- examples/distributed/deepseek_deepep/intranode: get_dispatch_layout.py:77-154,
-- dispatch.py:36-120, 191-210, 269-516, 546-747, combine.py:24-71, 119-352) and of
-- examples/distributed/allreduce/example_multimem_allreduce.py at 71e7145 (#221) passes
-- the TileScale classifier, except the grammar forms `Kernel`, `Tensor` and `prim_func`.
example : ["address_of", "alloc_fragment", "alloc_local", "alloc_shared", "alloc_var",
    "barrier_blocks", "bfloat16", "cast", "ceildiv", "clear", "copy", "float16", "float32",
    "get_rank", "get_thread_binding", "if_then_else", "int32", "ld", "min",
    "multimem_ld_reduce", "multimem_st", "MultimemReduceOp", "put_warp", "serial",
    "shuffle_elect", "st", "sync_blocks", "sync_threads", "sync_warp", "thread_return",
    "tma_copy", "tma_store_wait", "truncdiv", "tvm_warp_shuffle", "vectorized", "wait_ge",
    "wait_ne", "warp_any", "warp_reduce_sum"].all
      (fun field => VeriTile.TileLang.syntacticCall .tileScale (.str `T field)) = Bool.true := by
  decide +kernel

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
