import VeriTile.TileLang.DSL.Alloc
import VeriTile.TileLang.Exec.Footprint
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched

/-! #2804 K27.1 (`DC:20`, `threads = max(128, 32 * num_ranks)`) tests:
zero-move front-end support for 2-argument integer `max`/`min` in `Params.evalStatic`, `Program.bind`
host preludes (`Params.preludeBuiltins`), and `Alloc.extent` (`Program.kernelContext`).

- Admits `CachedNotifyCombinePatched.program` (`K27`) at the front end (`Program.bind`,
  `Program.kernelContext`, `Program.signature`, and `Exec.captures`) at `num_ranks ∈ {2, 4, 8}`
  (`threads = 128, 128, 256`). The quoted-launch cleared-row count stays 5/6 until host-prelude
  binding feeds `UnifiedLaunch`.
- Fails closed on Boolean operands, wrong arity, unbound names, non-positive thread extents
  (`max(0, -1)`), unknown prelude callees (`foo(1, 2)`), and shadowed `max`/`min` (factory/direct
  parameters, layout helpers, macros, and prelude/launch-body written targets). -/

namespace VeriTile.Tests.TileScalePreludeMax
open Lean VeriTile.TileLang

private def k27 : Program := VeriTile.Bench.References.CachedNotifyCombinePatched.program

/-! ## `Params.evalStatic` on 2-argument integer `max` / `min` -/

theorem evalStatic_max_128_64 :
    Params.evalStatic (.call `max [.pos (.integer 128), .pos (.binary .mul (.integer 32) (.integer 2))]) =
      .ok (.int 128) := by
  decide

theorem evalStatic_max_128_256 :
    Params.evalStatic (.call `max [.pos (.integer 128), .pos (.binary .mul (.integer 32) (.integer 8))]) =
      .ok (.int 256) := by
  decide

theorem evalStatic_min_neg :
    Params.evalStatic (.call `min [.pos (.neg (.integer 5)), .pos (.integer 3)]) =
      .ok (.int (-5)) := by
  decide

theorem evalStatic_max_bool_refused :
    (Params.evalStatic (.call `max [.pos (.boolean Bool.true), .pos (.integer 1)])).isOk = Bool.false := by
  decide

theorem evalStatic_max_arity_refused :
    (Params.evalStatic (.call `max [.pos (.integer 1), .pos (.integer 2), .pos (.integer 3)])).isOk =
      Bool.false := by
  decide

theorem evalStatic_unknown_call_refused :
    (Params.evalStatic (.call `foo [.pos (.integer 1), .pos (.integer 2)])).isOk = Bool.false := by
  decide

/-! ## K27.1 (`CachedNotifyCombinePatched.program`, `DC:20`) end-to-end prelude binding -/

private def k27Args (r sms : Nat) : Bindings :=
  [(`num_ranks, .integer r), (`num_sms, .integer sms)]

private def threadInts (kc : Except String KernelContext) : Except String (List (Option Nat)) :=
  kc.map fun c => c.threads.map fun
    | .integer n => some n
    | _ => none

theorem k27_kernelContext_threads_r2 :
    threadInts (k27.bind (k27Args 2 20) >>= Program.kernelContext) =
      .ok [some 128, some 1, some 1] := by
  decide

theorem k27_kernelContext_threads_r4 :
    threadInts (k27.bind (k27Args 4 20) >>= Program.kernelContext) =
      .ok [some 128, some 1, some 1] := by
  decide

theorem k27_kernelContext_threads_r8 :
    threadInts (k27.bind (k27Args 8 20) >>= Program.kernelContext) =
      .ok [some 256, some 1, some 1] := by
  decide

theorem k27_signature_entry_r2 :
    ((k27.bind (k27Args 2 20) >>= Program.signature).map (·.entry)) =
      .ok `cached_notify_combine_main := by
  decide

private def captureInt (p : Program) (args : Bindings) (name : Name) : Option Int :=
  match Exec.captures p args with
  | .ok cs => match cs.lookup name with
    | some (Expr.Scalar.integer k) => some k
    | _ => none
  | .error _ => none

theorem k27_capture_threads_r2 : captureInt k27 (k27Args 2 20) `threads = some 128 := by decide
theorem k27_capture_threads_r4 : captureInt k27 (k27Args 4 20) `threads = some 128 := by decide
theorem k27_capture_threads_r8 : captureInt k27 (k27Args 8 20) `threads = some 256 := by decide
theorem k27_capture_channels_r2 : captureInt k27 (k27Args 2 20) `num_channels = some 10 := by decide

/-! ## Refusal guards -/

-- Unbound K27 still refuses `kernelContext` (`threads` is not yet a closed positive integer).
theorem k27_unbound_kernelContext_refused :
    (k27.kernelContext).isOk = Bool.false := by
  decide

-- Non-positive `threads = max(0, -1)` fails closed in `kernelContext`.
private def nonPosThreadsProg : Program := tilescale {
  def f(r): {
    threads = max(0, -1);
    @T.prim_func def run(X: T.Tensor([4], "int32")): {
      with T.Kernel(1, threads=threads) as bx: {
        T.clear(X)
      }
    };
    return run
  }
}

theorem nonPosThreads_refused :
    ((nonPosThreadsProg.bind [(`r, .integer 2)] >>= Program.kernelContext).map (fun _ => ())) =
      .error "a thread extent must be a positive literal; bind the program first" := by
  decide

-- Unknown callee `foo(1, 2)` in a host prelude still fails closed as an undefined name.
private def unknownCalleeProg : Program := tilescale {
  def f(r): {
    threads = foo(1, 2);
    @T.prim_func def run(X: T.Tensor([4], "int32")): {
      with T.Kernel(1, threads=threads) as bx: {
        T.clear(X)
      }
    };
    return run
  }
}

theorem unknownCallee_refused :
    (unknownCalleeProg.bind [(`r, .integer 2)]).isOk = Bool.false := by
  decide

#guard (unknownCalleeProg.bind [(`r, .integer 2)]).map (fun _ => ()) ==
  .error "prelude assignment to threads reads undefined name foo"

-- #3026 B1: shadowed `max`/`min` by a factory prelude assignment (`max = 5; threads = max(1, 2)`)
-- must fail closed in `Program.bind`.
private def shadowMaxPreludeAssignProg : Program := tilescale {
  def f(r): {
    max = 5;
    threads = max(1, 2);
    @T.prim_func def run(X: T.Tensor([4], "int32")): {
      with T.Kernel(1, threads=threads) as bx: {
        T.clear(X)
      }
    };
    return run
  }
}

theorem shadowMaxPreludeAssign_refused :
    (shadowMaxPreludeAssignProg.bind [(`r, .integer 2)]).isOk = Bool.false := by
  decide

#guard (shadowMaxPreludeAssignProg.bind [(`r, .integer 2)]).map (fun _ => ()) ==
  .error "prelude builtin max may not be shadowed by a parameter, layout, macro or written target"

-- #3026 B1: shadowed `max` by a factory parameter (`def f(max): threads = max(1, 2)`) must fail
-- closed in `Program.bind`.
private def shadowMaxFactoryParamProg : Program := tilescale {
  def f(max): {
    threads = max(1, 2);
    @T.prim_func def run(X: T.Tensor([4], "int32")): {
      with T.Kernel(1, threads=threads) as bx: {
        T.clear(X)
      }
    };
    return run
  }
}

theorem shadowMaxFactoryParam_refused :
    (shadowMaxFactoryParamProg.bind [(`max, .integer 3)]).isOk = Bool.false := by
  decide

#guard (shadowMaxFactoryParamProg.bind [(`max, .integer 3)]).map (fun _ => ()) ==
  .error "prelude builtin max may not be shadowed by a parameter, layout, macro or written target"

-- #3026 B1: shadowed `max` by a layout helper name must fail closed in `Program.bind`.
private def shadowMaxLayoutProg : Program :=
  let base : Program := tilescale {
    def f(r): {
      threads = max(64, 32 * r);
      @T.prim_func def run(X: T.Tensor([4], "int32")): {
        with T.Kernel(1, threads=threads) as bx: {
          T.clear(X)
        }
      };
      return run
    }
  }
  { base with layouts := [{
      name := `max
      param := `x
      shape := .integer 4
      coordinates := [`i]
      mapping := .ident `i }] }

theorem shadowMaxLayout_refused :
    (shadowMaxLayoutProg.bind [(`r, .integer 2)]).isOk = Bool.false := by
  decide

#guard (shadowMaxLayoutProg.bind [(`r, .integer 2)]).map (fun _ => ()) ==
  .error "prelude builtin max may not be shadowed by a parameter, layout, macro or written target"

-- #3026 B1: shadowed `min` by a `prim_func` prelude target must fail closed in `Program.bind`.
private def shadowMinPrimPreludeProg : Program := tilescale {
  def f(r): {
    @T.prim_func def run(X: T.Tensor([4], "int32")): {
      min = 7;
      with T.Kernel(1, threads=min(64, 32 * r)) as bx: {
        T.clear(X)
      }
    };
    return run
  }
}

theorem shadowMinPrimPrelude_refused :
    (shadowMinPrimPreludeProg.bind [(`r, .integer 2)]).isOk = Bool.false := by
  decide

#guard (shadowMinPrimPreludeProg.bind [(`r, .integer 2)]).map (fun _ => ()) ==
  .error "prelude builtin min may not be shadowed by a parameter, layout, macro or written target"

-- #3026 B1: shadowed `min` by a direct JIT kernel parameter must fail closed in `Program.bind`.
private def shadowMinDirectParamProg : Program :=
  { nonPosThreadsProg with
    definition := .direct {
      name := `run
      params := [.required `min, .tensor `X (.tuple [.integer 4]) (.string "int32")]
      body := [.kernel [.pos (.integer 1), .keyword `threads (.call `min [.pos (.integer 64), .pos (.integer 32)])]
        [`bx] [.invoke `T.clear [.pos (.ident `X)]]] } }

theorem shadowMinDirectParam_refused :
    (shadowMinDirectParamProg.bind [(`min, .integer 3)]).isOk = Bool.false := by
  decide

#guard (shadowMinDirectParamProg.bind [(`min, .integer 3)]).map (fun _ => ()) ==
  .error "prelude builtin min may not be shadowed by a parameter, layout, macro or written target"

-- #3026 B3: shadowed `max` by a launch-body `T.alloc_var` in a factory kernel must fail closed
-- in `Program.bind` (device-side `staticInit` / `tryFoldPow` safety).
private def shadowMaxLaunchBodyProg : Program := tilescale {
  def f(r): {
    @T.prim_func def run(X: T.Tensor([4], "int32")): {
      with T.Kernel(1, threads=128) as bx: {
        max = T.alloc_var("int32");
        x = T.alloc_var("int32", init=max(1, 2));
        T.clear(X)
      }
    };
    return run
  }
}

theorem shadowMaxLaunchBody_refused :
    (shadowMaxLaunchBodyProg.bind [(`r, .integer 2)]).isOk = Bool.false := by
  decide

#guard (shadowMaxLaunchBodyProg.bind [(`r, .integer 2)]).map (fun _ => ()) ==
  .error "prelude builtin max may not be shadowed by a parameter, layout, macro or written target"

-- #3026 B3: shadowed `max` inside a factory macro parameter/body must fail closed in `Program.bind`.
private def shadowMaxMacroBodyProg : Program :=
  match nonPosThreadsProg.definition with
  | .factory f _ prim ret =>
    let m : Procedure := {
      name := `helper
      params := [.required `max]
      body := [] }
    { nonPosThreadsProg with definition := .factory f [m] prim ret }
  | _ => nonPosThreadsProg

theorem shadowMaxMacroBody_refused :
    (shadowMaxMacroBodyProg.bind [(`r, .integer 2)]).isOk = Bool.false := by
  decide

#guard (shadowMaxMacroBodyProg.bind [(`r, .integer 2)]).map (fun _ => ()) ==
  .error "prelude builtin max may not be shadowed by a parameter, layout, macro or written target"

-- #3026 B3: shadowed `min` by a launch-body `T.alloc_var` in a direct JIT kernel must fail closed
-- in `Program.bind`.
private def shadowMinDirectBodyProg : Program :=
  { nonPosThreadsProg with
    definition := .direct {
      name := `run
      params := [.required `r, .tensor `X (.tuple [.integer 4]) (.string "int32")]
      body := [.kernel [.pos (.integer 1), .keyword `threads (.integer 128)] [`bx] [
        .assign (.variable `min) (.call `T.alloc_var [.pos (.string "int32")]),
        .invoke `T.clear [.pos (.ident `X)]]] } }

theorem shadowMinDirectBody_refused :
    (shadowMinDirectBodyProg.bind [(`r, .integer 2)]).isOk = Bool.false := by
  decide

#guard (shadowMinDirectBodyProg.bind [(`r, .integer 2)]).map (fun _ => ()) ==
  .error "prelude builtin min may not be shadowed by a parameter, layout, macro or written target"

/-! ## Axiom cleanliness audit -/

#axiomsClean VeriTile.Tests.TileScalePreludeMax.evalStatic_max_128_64
#axiomsClean VeriTile.Tests.TileScalePreludeMax.evalStatic_max_128_256
#axiomsClean VeriTile.Tests.TileScalePreludeMax.evalStatic_min_neg
#axiomsClean VeriTile.Tests.TileScalePreludeMax.k27_kernelContext_threads_r2
#axiomsClean VeriTile.Tests.TileScalePreludeMax.k27_kernelContext_threads_r4
#axiomsClean VeriTile.Tests.TileScalePreludeMax.k27_kernelContext_threads_r8
#axiomsClean VeriTile.Tests.TileScalePreludeMax.k27_signature_entry_r2
#axiomsClean VeriTile.Tests.TileScalePreludeMax.k27_capture_threads_r2
#axiomsClean VeriTile.Tests.TileScalePreludeMax.k27_capture_threads_r4
#axiomsClean VeriTile.Tests.TileScalePreludeMax.k27_capture_threads_r8
#axiomsClean VeriTile.Tests.TileScalePreludeMax.k27_capture_channels_r2
#axiomsClean VeriTile.Tests.TileScalePreludeMax.k27_unbound_kernelContext_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.nonPosThreads_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.unknownCallee_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.shadowMaxPreludeAssign_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.shadowMaxFactoryParam_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.shadowMaxLayout_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.shadowMinPrimPrelude_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.shadowMinDirectParam_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.shadowMaxLaunchBody_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.shadowMaxMacroBody_refused
#axiomsClean VeriTile.Tests.TileScalePreludeMax.shadowMinDirectBody_refused

end VeriTile.Tests.TileScalePreludeMax
