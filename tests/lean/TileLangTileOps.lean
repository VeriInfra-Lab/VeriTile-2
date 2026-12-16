import VeriTile.TileLang

/-! A3.6 (#88) tile-operator and annotation calls. -/
namespace TileLangTileOpsTests
open Lean VeriTile.TileLang

/-- The `T.gemm` call sites of the pinned GEMM examples, in this order (tile-ai/tilelang@35850c06):
`examples/gemm/example_gemm.py:22`; `examples/gemm/example_gemm_autotune_early_stop.py:62`;
`examples/gemm/example_gemm_autotune.py:144-149` (one call over six lines, trailing comma);
`examples/linear_attention/example_retention_fwd.py:61, 66, 69, 76`;
`examples/linear_attention/example_linear_attn_bwd.py:75, 79, 113`. -/
private def gemmSites : Program := tilelang {
  @tilelang.jit def sites(X, Y): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=128) as b: {
      T.gemm(A_shared, B_shared, C_local);
      T.gemm(A_shared, B_shared, C_local, transpose_B=True);
      T.gemm(
                        A_shared,
                        B_shared,
                        C_local,
                        transpose_B=True,
                    );
      T.gemm(q, k, s, clear_accum=True, transpose_B=True);
      T.gemm(q, h_shared, o, clear_accum=True);
      T.gemm(s_shared, v, o);
      T.gemm(k, v, h, transpose_A=True);
      T.gemm(do, v, ds, transpose_B=True, clear_accum=True);
      T.gemm(ds_shared, k, dq, clear_accum=True);
      T.gemm(q, do, dh, transpose_A=True)
    }; return Out
  }
}

private def ops? (p : Program) : Option (List TileOpCall) :=
  match p.tileOps with | .ok cs => some cs | .error _ => none
private def id (n : Name) : Value := .ident n
private def yes : Option Value := some (.boolean true)

#guard gemmSites.accepted

-- Each call binds to the pinned parameters; an omitted keyword is `none` (the pinned default).
private def gemm (a b c : Name) (ta tb cl : Option Value := none) : TileOpCall :=
  ⟨`T.gemm, [(`A, some (id a)), (`B, some (id b)), (`C, some (id c)),
    (`transpose_A, ta), (`transpose_B, tb), (`policy, none), (`clear_accum, cl)]⟩
#guard ops? gemmSites == some [
  gemm `A_shared `B_shared `C_local, gemm `A_shared `B_shared `C_local (tb := yes),
  gemm `A_shared `B_shared `C_local (tb := yes), gemm `q `k `s (tb := yes) (cl := yes),
  gemm `q `h_shared `o (cl := yes), gemm `s_shared `v `o, gemm `k `v `h (ta := yes),
  gemm `do `v `ds (tb := yes) (cl := yes), gemm `ds_shared `k `dq (cl := yes),
  gemm `q `do `dh (ta := yes)]

-- The other operators and the two annotations, each elaborated to its contract.
private def others : Program := tilelang {
  @tilelang.jit def others(X, Y): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=128) as b: {
      T.copy(X, Y);
      T.reduce_sum(X, Y, 1);
      T.reduce_max(X, Y, dim=1, clear=False);
      T.reduce_min(X, Y, dim=0);
      T.reduce_absmax(X, Y);
      T.reduce_abssum(X, Y, dim=1);
      T.cumsum(X, Y, dim=1, reverse=True);
      T.cumsum(src=X);
      T.clear(X);
      T.fill(X, 0);
      T.atomic_add(X, Y);
      T.atomic_max(X, Y);
      T.atomic_min(X, Y);
      T.finalize_reducer(R);
      T.finalize_reducer(R, Y);
      T.use_swizzle(10);
      T.use_swizzle(panel_size=8, enable=False);
      T.annotate_layout({X: L})
    }; return Out
  }
}

#guard others.accepted
#guard (ops? others).map (·.map (·.contract)) == some [`T.copy, `T.reduce_sum, `T.reduce_max,
  `T.reduce_min, `T.reduce_absmax, `T.reduce_abssum, `T.cumsum, `T.cumsum, `T.clear, `T.fill,
  `T.atomic_add, `T.atomic_max, `T.atomic_min, `T.finalize_reducer, `T.finalize_reducer,
  `T.use_swizzle, `T.use_swizzle, `T.annotate_layout]
#guard (ops? others).map (·.map (·.erasable)) == some (List.replicate 15 false ++ [true, true, true])
#guard ((ops? others).bind (·[6]?)) == some ⟨`T.cumsum,
  [(`src, some (id `X)), (`dst, some (id `Y)), (`dim, some (.integer 1)), (`reverse, yes)]⟩
#guard ((ops? others).bind (·[7]?)) == some ⟨`T.cumsum,
  [(`src, some (id `X)), (`dst, none), (`dim, none), (`reverse, none)]⟩
#guard ((ops? others).bind (·[16]?)) == some ⟨`T.use_swizzle,
  [(`panel_size, some (.integer 8)), (`order, none), (`enable, some (.boolean false))]⟩

/-! Parse failures and admission limits. -/

private def eager (device : String) : String :=
  "tilelang { @tilelang.jit def f(X, Y): {Out = T.empty([1], T.float32); " ++
  "with T.Kernel(1, threads=32) as b: {" ++ device ++ "}; return Out} }"

private def checkAdmission (body : String) (expected : Bool) : Elab.Command.CommandElabM Unit := do
  let code := "#guard (" ++ eager body ++ ").accepted == " ++ toString expected
  match Parser.runParserCategory (← getEnv) `command code with
  | .ok stx => Elab.Command.elabCommand stx
  | .error e => throwError "expected a quoted typed program: {e}: {body}"

private def parses (body : String) : Elab.Command.CommandElabM Bool :=
  return (Parser.runParserCategory (← getEnv) `term (eager body)).isOk

run_cmd
  -- An unknown keyword is a parse failure, on every tile operator and annotation.
  for body in ["T.gemm(A, B, C, trans_A=True)", "T.gemm(A, B, C, trans_B=True)",
      "T.gemm(A, B, C, clear=True)", "T.copy(X, Y, unknown_kw=0)", "T.reduce_max(X, Y, keepdim=True)",
      "T.reduce_abssum(X, Y, clear=True)", "T.cumsum(X, axis=0)", "T.fill(X, 0, unknown_kw=0)",
      "T.clear(X, unknown_kw=0)", "T.atomic_max(X, Y, use_tma=True)", "T.finalize_reducer(R, out=Y)",
      "T.use_swizzle(8, panel=2)", "T.annotate_layout({X: L}, unknown_kw=0)",
      "Z = T.atomic_add(X, Y, unknown_kw=0)"] do
    if ← parses body then throwError "unexpected parse: {body}"
  -- A pinned but unadmitted keyword parses and fails admission.
  for body in ["T.gemm(A, B, C, mbar=M)", "T.copy(X, Y, disable_tma=True)",
      "T.reduce_max(X, Y, 1, batch=2)", "T.atomic_add(X, Y, return_prev=True)",
      "T.cumsum(X, annotations=A)"] do
    checkAdmission body false
  -- Binding: missing required operands, too many positional operands, a keyword repeating a
  -- positional one, and duplicate keywords fail admission.
  for body in ["T.gemm(A, B)", "T.gemm(A, B, C, True, False, P, True, M)",
      "T.gemm(A, B, C, True, transpose_A=False)", "T.gemm(A, B, C, policy=P, policy=P)",
      "T.finalize_reducer()", "T.cumsum(dst=Y)", "T.copy(X)"] do
    checkAdmission body false
  -- Keywords for required parameters and positional optional ones bind as in Python.
  for body in ["T.gemm(A, B, C=Z)", "T.gemm(A, B, C, True, True, P, True)",
      "T.gemm(A_shared, B_shared, C_local, transpose_A=True, transpose_B=True, clear_accum=True)"] do
    checkAdmission body true
  -- #1323: `T.alloc_reducer` is a top-level launch allocation, with keyword-only literals.
  checkAdmission "R = T.alloc_reducer([1], T.float32, op=\"sum\")" true
  checkAdmission "R = T.alloc_reducer([1], T.float32, \"sum\")" false

-- #1329 review B1: TileScale keeps its pre-#88 operator forms. The TileScale pin's
-- `finalize_reducer(reducer, batch=1)` has no `dst`, so neither call below may bind `dst`.
private def checkScale (body : String) (expected : Bool) : Elab.Command.CommandElabM Unit := do
  let code := "#guard (" ++ (eager body).replace "tilelang {" "tilescale {" ++ ").accepted == " ++
    toString expected
  match Parser.runParserCategory (← getEnv) `command code with
  | .ok stx => Elab.Command.elabCommand stx
  | .error e => throwError "expected a quoted typed program: {e}: {body}"

run_cmd
  checkScale "T.finalize_reducer(X, dst=Y)" false
  checkScale "T.finalize_reducer(X, 4)" false
  checkAdmission "T.finalize_reducer(X, 4)" true
  checkScale "T.gemm(A, B, C, clear_accum=True)" false
  for body in ["T.clear(X)", "T.copy(X, Y)", "T.atomic_add(X, Y, dst_pe=b)",
      "T.gemm(A, B, C, transpose_B=True, policy=P)"] do
    checkScale body true

/-- An admitted TileScale program: `Program.tileOps` refuses it instead of reading it with
the TileLang signatures. -/
private def scaleProgram : Program := tilescale {
  @tilelang.jit def f(X, Y): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=32) as b: {T.clear(X)};
    return Out
  }
}

#guard scaleProgram.accepted
#guard match scaleProgram.tileOps with
  | .error e => e == "tile-operator contracts follow the TileLang pin; TileScale programs are not elaborated"
  | .ok _ => false

end TileLangTileOpsTests
