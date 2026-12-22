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
      ("T.atom_add(X[0], 1, scope=\"sys\", sem=\"acq_rel\")", Bool.true),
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

-- #2595 (sub-step 2.1, Q2): `syntacticCall .tileScale` accepts `"atom_add"`,
-- while `syntacticCall .tileLang` still rejects it.
example :
    VeriTile.TileLang.syntacticCall .tileScale (.str `T "atom_add") = Bool.true ∧
    VeriTile.TileLang.syntacticCall .tileLang (.str `T "atom_add") = Bool.false := by
  decide +kernel

-- #1606, TileScale 71e71457. Small operand-renamed excerpts of upstream calls.
-- Every negative must elaborate too: a parser error cannot pass as a refusal.
private def checkAdmission (body : String) (expected : Bool) : Elab.Command.CommandElabM Unit := do
  let code := "#guard (tilescale { @tilelang.jit def f(X, Y): {Out = T.empty([1], T.float32); " ++
    "with T.Kernel(1, threads=32) as b: {" ++ body ++ "}; return Out} }).accepted == Bool." ++
    toString expected
  match Parser.runParserCategory (← getEnv) `command code with
  | .ok stx => Elab.Command.elabCommand stx
  | .error e => throwError "expected a quoted TileScale program: {body}: {e}"

run_cmd
  -- testing/python/distributed/primitives: comm/test_put_get.py:79–103,172,220–226,
  -- sync/test_signal_wait.py:33–42 and comm/test_remote_tma_copy.py:97.
  -- The src_pe probe isolates lines 29–39 without the unadmitted disable_tma hint.
  -- examples/distributed: allreduce/example_multimem_allreduce.py:81–89 and
  -- gemm_allreduce/example_gemm_ar_specialized.py:189.
  for call in [
      "T.ld(X[0], Y[0], src_pe=1)",
      "T.st(Y[0], 1, scope=\"sys\", sem=\"release\", dst_pe=1)",
      "T.wait_ge(X[0], 1, scope=\"sys\", semantics=\"acquire\")",
      "T.put_block(src=T.address_of(X[0]), dst=T.address_of(Y[0]), size=1, dst_pe=1)",
      "T.put_warp(T.address_of(X[0]), T.address_of(Y[0]), 1, dst_pe=1, unroll_factor=4)",
      "T.multimem_st(X, Y[0:1])",
      "T.copy(X[0:1], Y[0:1], dst_pe=1)", "T.copy(X[0:1], Y[0:1], src_pe=1)"] do
    checkAdmission call Bool.true
    checkAdmission ("v = " ++ call) Bool.false
  for expr in ["T.get_rank()", "T.get_num_ranks()", "T.get_thread_binding()",
      "T.get_thread_binding(0)", "T.get_thread_bindings()", "T.get_thread_extent(dim=0)",
      "T.get_thread_extents()", "T.address_of(X[0])"] do
    checkAdmission ("v = " ++ expr) Bool.true
    checkAdmission expr Bool.false
  for cmp in ["eq", "ne", "ge", "le", "gt", "lt"] do
    let wait := "T.wait_" ++ cmp
    checkAdmission (wait ++ "(X[0], 1, 0)") Bool.true
    checkAdmission (wait ++ "(X[0], 1, 0, \"gpu\")") Bool.false
  for call in [
      "T.ld(X[0], Y[0], \"gpu\", \"weak\", False, True)",
      "T.ld(src=X[0], value=Y[0], nc=True)",
      "T.wait_eq(X[0], 1, peer=0, semantics=\"acquire\", scope=\"sys\")",
      "T.put_warp(X, Y, 1, 1, 4, enable_aggressive_vectorize=False)",
      "T.copy(X, Y, dst_pe=1, src_pe=0)"] do
    checkAdmission call Bool.true
  for call in [
      "T.ld(X[0])", "T.ld(X[0], Y[0], scope=\"sys\", nc=True)",
      "T.ld(X[0], Y[0], \"gpu\", \"acquire\", False, True)",
      "T.st(Y[0], 1, nc=True)", "T.wait_ne(X[0], 1, 0, peer=1)",
      "T.wait_ge(X[0], 1, sem=\"acquire\")", "T.put_block(X, Y, 1, unroll_factor=4)",
      "T.put_warp(X, Y)", "T.multimem_st(X, Y, 1)", "T.copy(X, Y, 1)",
      "T.copy(X, Y, annotations=1)", "T.tma_copy(X, Y, dst_pe=1)",
      "v = T.get_rank(1)", "v = T.get_thread_binding(0, 1)",
      "v = T.address_of(X)", "v = T.address_of(X[0:1])"] do
    checkAdmission call Bool.false
  -- Q2 (a′): compare the top-level local allocation in test_signal_wait.py:33
  -- with the nested positions in 9ba8a605 intranode/dispatch.py:81,107.
  for alloc in ["v = T.alloc_local([1], \"int32\")", "v = T.alloc_var(\"int32\")"] do
    checkAdmission alloc Bool.true
    checkAdmission ("if b == 0: {" ++ alloc ++ "}") Bool.false

-- #2595 (sub-step 2.1): TileScale admissions for barrier_blocks, sync_blocks,
-- atom_add, get_block, get_warp, and warp operations; verify rejection in
-- `tilelang { }` mode (either parse rejection for non-TileLang names, or
-- `Program.accepted == false` for exported TileLang warp names).
private def checkTileLangRejected (body : String) (expectParse : Bool) :
    Elab.Command.CommandElabM Unit := do
  let termSrc := "tilelang { @tilelang.jit def f(X, Y): {Out = T.empty([1], T.float32); " ++
    "with T.Kernel(1, threads=32) as b: {" ++ body ++ "}; return Out} }"
  let parsed := Parser.runParserCategory (← getEnv) `term termSrc
  unless parsed.isOk == expectParse do
    throwError "TileLang parse expectation mismatch for {body}: isOk={parsed.isOk}, expected={expectParse}"
  if expectParse then
    let code := "#guard (" ++ termSrc ++ ").accepted == Bool.false"
    match Parser.runParserCategory (← getEnv) `command code with
    | .ok stx => Elab.Command.elabCommand stx
    | .error e => throwError "expected quoted TileLang program: {body}: {e}"

run_cmd
  -- Statement-only admissions: barrier_blocks, sync_blocks, get_block, get_warp, sync_warp.
  for call in [
      "T.barrier_blocks(X[0])",
      "T.barrier_blocks(barrier=X[0])",
      "T.sync_blocks(X[0])",
      "T.sync_blocks(barrier=X[0])",
      "T.get_block(T.address_of(X[0]), T.address_of(Y[0]), 1)",
      "T.get_block(src=T.address_of(X[0]), dst=T.address_of(Y[0]), size=1, src_pe=1)",
      "T.get_block(X, Y, 1, 1)",
      "T.get_warp(X, Y, 1)",
      "T.get_warp(T.address_of(X[0]), T.address_of(Y[0]), 1, src_pe=1, unroll_factor=4)",
      "T.get_warp(X, Y, 1, 1, 4, enable_aggressive_vectorize=False)",
      "T.sync_warp()",
      "T.sync_warp(1)",
      "T.sync_warp(mask=1)"] do
    checkAdmission call Bool.true
    checkAdmission ("v = " ++ call) Bool.false

  -- Both statement and expression contexts: T.atom_add (comm.py:122 returns previous uint32).
  for call in [
      "T.atom_add(X[0], 1)",
      "T.atom_add(X[0], 1, scope=\"gpu\", sem=\"acq_rel\")",
      "T.atom_add(target=X[0], value=1, sem=\"release\", scope=\"sys\")",
      "T.atom_add(X[0], 1, \"sys\", \"relaxed\")"] do
    checkAdmission call Bool.true
    checkAdmission ("v = " ++ call) Bool.true

  -- Expression-only warp operations.
  for expr in [
      "T.warp_any(X[0])",
      "T.warp_any(X[0], -1)",
      "T.warp_any(value=X[0], mask=-1)",
      "T.warp_reduce_sum(X[0])",
      "T.warp_reduce_sum(value=X[0])",
      "T.warp_reduce_max(X[0])",
      "T.warp_reduce_max(value=X[0])",
      "T.warp_reduce_min(X[0])",
      "T.warp_reduce_min(value=X[0])",
      "T.warp_reduce_bitand(X[0])",
      "T.warp_reduce_bitand(value=X[0])",
      "T.warp_reduce_bitor(X[0])",
      "T.warp_reduce_bitor(value=X[0])",
      "T.shuffle_elect(32)",
      "T.shuffle_elect(thread_extent=32)",
      "T.tvm_warp_shuffle(-1, X[0], 0, 32, 32)",
      "T.tvm_warp_shuffle(-1, X[0], warp_id=0, width=32, warp_size=32)",
      "T.tvm_warp_shuffle_up(-1, X[0], 1, 32, 32)",
      "T.tvm_warp_shuffle_up(-1, X[0], offset=1, width=32, warp_size=32)",
      "T.tvm_warp_shuffle_down(-1, X[0], 1, 32, 32)",
      "T.tvm_warp_shuffle_down(-1, X[0], offset=1, width=32, warp_size=32)",
      "T.shfl_sync(X[0], 0)",
      "T.shfl_sync(X[0], 0, 32, -1)",
      "T.shfl_sync(value=X[0], srcLane=0, width=32, mask=-1)",
      "T.shfl_down(X[0], 1)",
      "T.shfl_down(X[0], 1, 32, -1)",
      "T.shfl_down(value=X[0], delta=1, width=32, mask=-1)",
      "T.shfl_up(X[0], 1)",
      "T.shfl_up(X[0], 1, 32, -1)",
      "T.shfl_up(value=X[0], delta=1, width=32, mask=-1)",
      "T.shfl_xor(X[0], 1)",
      "T.shfl_xor(X[0], 1, 32, -1)",
      "T.shfl_xor(value=X[0], delta=1, width=32, mask=-1)"] do
    checkAdmission ("v = " ++ expr) Bool.true
    checkAdmission expr Bool.false

  -- Negative arity and keyword checks (every negative still elaborates in TileScale).
  for bad in [
      "T.barrier_blocks()",
      "T.barrier_blocks(X[0], 1)",
      "T.barrier_blocks(barrier_signal=X[0])",
      "T.sync_blocks()",
      "T.sync_blocks(X[0], 1)",
      "T.sync_blocks(bar=X[0])",
      "T.atom_add(X[0])",
      "v = T.atom_add(X[0])",
      "T.atom_add(X[0], 1, \"gpu\", \"relaxed\", 0)",
      "v = T.atom_add(X[0], 1, \"gpu\", \"relaxed\", 0)",
      "T.atom_add(X[0], 1, dst_pe=1)",
      "v = T.atom_add(X[0], 1, semantics=\"acquire\")",
      "T.get_block(X, Y)",
      "T.get_block(X, Y, 1, dst_pe=1)",
      "T.get_block(X, Y, 1, unroll_factor=4)",
      "T.get_warp(X, Y)",
      "T.get_warp(X, Y, 1, dst_pe=1)",
      "T.get_warp(X, Y, 1, 1, 4, False, 0)",
      "T.sync_warp(1, 2)",
      "T.sync_warp(width=32)",
      "v = T.warp_any()",
      "v = T.warp_any(X[0], -1, 0)",
      "v = T.warp_any(X[0], width=32)",
      "v = T.warp_reduce_sum()",
      "v = T.warp_reduce_sum(X[0], 1)",
      "v = T.warp_reduce_sum(val=X[0])",
      "v = T.warp_reduce_max()",
      "v = T.warp_reduce_min(X[0], 1)",
      "v = T.warp_reduce_bitand(val=X[0])",
      "v = T.warp_reduce_bitor()",
      "v = T.shuffle_elect()",
      "v = T.shuffle_elect(32, 0)",
      "v = T.shuffle_elect(width=32)",
      "v = T.tvm_warp_shuffle(-1, X[0], 0, 32)",
      "v = T.tvm_warp_shuffle(-1, X[0], offset=0, width=32, warp_size=32)",
      "v = T.tvm_warp_shuffle_up(-1, X[0], 1, 32)",
      "v = T.tvm_warp_shuffle_up(-1, X[0], warp_id=1, width=32, warp_size=32)",
      "v = T.tvm_warp_shuffle_down(-1, X[0], 1, 32)",
      "v = T.tvm_warp_shuffle_down(-1, X[0], warp_id=1, width=32, warp_size=32)",
      "v = T.shfl_sync(X[0])",
      "v = T.shfl_sync(X[0], 0, 32, -1, 0)",
      "v = T.shfl_sync(X[0], delta=0)",
      "v = T.shfl_down(X[0])",
      "v = T.shfl_down(X[0], srcLane=1)",
      "v = T.shfl_up(X[0], 1, 32, -1, 0)",
      "v = T.shfl_xor(X[0], srcLane=1)"] do
    checkAdmission bad Bool.false

  -- Every newly admitted op is rejected in `tilelang { }` mode.
  -- TileScale-only names fail the TileLang parser (`expectParse = false`):
  for body in [
      "T.barrier_blocks(X[0])",
      "T.sync_blocks(X[0])",
      "T.atom_add(X[0], 1)",
      "v = T.atom_add(X[0], 1)",
      "T.get_block(X, Y, 1, 1)",
      "T.get_warp(X, Y, 1, 1)",
      "v = T.warp_any(X[0])"] do
    checkTileLangRejected body Bool.false
  -- Exported TileLang warp names parse in `tilelang { }` but remain unadmitted (`accepted = false`):
  for body in [
      "T.sync_warp()",
      "v = T.warp_reduce_sum(X[0])",
      "v = T.warp_reduce_max(X[0])",
      "v = T.warp_reduce_min(X[0])",
      "v = T.warp_reduce_bitand(X[0])",
      "v = T.warp_reduce_bitor(X[0])",
      "v = T.shuffle_elect(32)",
      "v = T.tvm_warp_shuffle(-1, X[0], 0, 32, 32)",
      "v = T.tvm_warp_shuffle_up(-1, X[0], 1, 32, 32)",
      "v = T.tvm_warp_shuffle_down(-1, X[0], 1, 32, 32)",
      "v = T.shfl_sync(X[0], 0)",
      "v = T.shfl_down(X[0], 1)",
      "v = T.shfl_up(X[0], 1)",
      "v = T.shfl_xor(X[0], 1)"] do
    checkTileLangRejected body Bool.true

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
