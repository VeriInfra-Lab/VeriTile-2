import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.LaunchRewrite
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched

/-! #2804 P5. Serial loops whose header the loop cursor evaluates in the frame it reaches them in
(`Scale.Unroll.dynamic?`, `Unroll.dynPlan`), as the pin does: the trip count and the iteration
values of TileScale `9ba8a605` `T.serial(start, stop, step)` with a literal step, evaluated
once, at loop entry. The positive site is the quoted K23 `DD:67`
`for i in T.serial(num_local_experts)`, whose bound is a name; the K27 `DC:52` header
`T.serial(token_end_idx - 1, token_start_idx - 1, -32)` evaluates too, but its body of seven
statements keeps the DL-121 refusal. -/
namespace TileScaleCursorLoopDynamicTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def frame (names : List (Name × Expr.Scalar)) (fixed : List Name := []) : Expr.Frame :=
  ⟨.single default, names, fixed, none⟩
private def cta : Cta := ⟨0, [0]⟩
private def ctx : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta }
private def w : Worker := ⟨ctx, some (0, 0)⟩
private def okChk : List Statement → Expr.Frame → Except String Unit := fun _ _ => .ok ()
private noncomputable def walk (l : List Statement) (f : Expr.Frame) : Except String (List Statement) :=
  ((Unroll.walkL w [] okChk l [] (.leaf (okChk []) [])).run f).map Prod.snd

private def idx (b : Name) (xs : List Value) : Value := .index b (xs.map .atIndex)
private def site : Statement :=
  .invoke `T.st [.pos (idx `out [.ident `i]), .pos (.integer 1), .keyword `dst_pe (.integer 0)]
private def loop (args : List Value) (body : List Statement := [site]) : Statement :=
  .loop [`i] `T.serial (args.map .pos) body
private def units (vs : List Nat) : List Statement := vs.map fun v => Unroll.unit `i v [site]

/-! ## The quoted references -/

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def loopsOf (p : Program) : List Statement := (kernelBody p).flatMap Statement.loops

/-- K23 `DD:67`, with its `DD:68` `T.st` body, as quoted. -/
private def dd67 : Option Statement :=
  (loopsOf VeriTile.Bench.References.NotifyDispatchPatched.programP1).find? fun
    | .loop _ `T.serial [.pos (.ident `num_local_experts)] [.invoke `T.st _] => Bool.true
    | _ => Bool.false
/-- K27 `DC:52`, as quoted. -/
private def dc52 : Option Statement :=
  (loopsOf VeriTile.Bench.References.CachedNotifyCombinePatched.program).find? fun
    | .loop [`token_idx_tail] .. => Bool.true
    | _ => Bool.false

-- K23 `DD:67` is admitted: one `T.st` that binds nothing, a header that reads no buffer and the
-- default step 1. Before #2804 P5 its name bound failed `Unroll.plan?`, which needs literals.
#guard match dd67 with
  | some s => (Unroll.plan? [] s).isNone && (Unroll.dynamic? [] s).isSome
  | none => Bool.false
-- In the rewritten launch (`Nested.rewrittenLaunchAt`) the store hoist binds the memory-reading
-- `DD:68` value first (`MemCut.hoistStores`), so the body has two statements and the loop is
-- refused by name: a site after a local prefix in the iteration needs a scoped walk.
#guard match dd67 with
  | some (.loop bs it args body) =>
    (MemCut.hoistStores body).length == 2 &&
      (Unroll.dynamic? [] (.loop bs it args (MemCut.hoistStores body))).isNone
  | _ => Bool.false
-- K27 `DC:52`: the header evaluates (step `-32` is a literal, no buffer is read), but the body
-- has seven statements, so `dynamic?` refuses it and the walk keeps the DL-121 refusal.
#guard match dc52 with
  | some s@(.loop _ _ _ body) => match s.loopForm with
    | .ok l => body.length == 7 && !valuesReadMemory (loopValues l) &&
        l.ranges.all (Unroll.literalStep ·.step) && (Unroll.dynamic? [] s).isNone
    | .error _ => Bool.false
  | _ => Bool.false

/-! ## Accepted: the header is evaluated at loop entry -/

-- `T.serial(n)` with `n = 2`: the walk stops before the first of two unit iterations.
example : walk [loop [.ident `n]] (frame [(`n, .integer 2)]) = .ok (units [0, 1]) := by rfl'
-- The K27 `DC:52` header on a one-site body: `T.serial(e - 1, s - 1, -32)` with `s = 0`,
-- `e = 70` visits 69, 37, 5 (`ceildiv(69 - (-1), 32) = 3` iterations).
private def dc52Header : List Value :=
  [.binary .sub (.ident `e) (.integer 1), .binary .sub (.ident `s) (.integer 1), .neg (.integer 32)]
example : walk [loop dc52Header] (frame [(`s, .integer 0), (`e, .integer 70)]) =
    .ok (units [69, 37, 5]) := by rfl'
-- A stepped header `T.serial(a, b, 3)`: 1, 4, 7 below 8.
example : walk [loop [.ident `a, .ident `b, .integer 3]] (frame [(`a, .integer 1), (`b, .integer 8)]) =
    .ok (units [1, 4, 7]) := by rfl'
-- No iteration: the walk goes on past the loop, here to the end.
example : walk [loop [.ident `n]] (frame [(`n, .integer 0)]) = .ok [] := by rfl'
example : walk [loop dc52Header] (frame [(`s, .integer 5), (`e, .integer 5)]) = .ok [] := by rfl'
-- The statements after the loop stay after the iterations.
example : walk [loop [.ident `n], site] (frame [(`n, .integer 1)]) = .ok (units [0] ++ [site]) := by
  rfl'

/-- The unit iterations have the loop's meaning wherever the header evaluates (`dynamic_run`). -/
theorem dynamic_meaning (f : Expr.Frame) (vs : List Nat)
    (hp : Unroll.dynPlan ⟨.serial, [⟨`i, .integer 0, .ident `n, .integer 1⟩], [site]⟩ `i f = .ok vs) :
    (stmtFx w (loop [.ident `n])).run f = (stmtsFx w (Unroll.units `i site vs)).run f :=
  Unroll.dynamic_run w (signals := []) (by rfl') hp

/-! ## Refused -/

-- A header that reads a buffer: the pin's C loop re-reads it before every iteration.
#guard (Unroll.dynamic? [] (loop [idx `n [.integer 0]])).isNone
example : walk [loop [idx `n [.integer 0]]] (frame []) = .error Nested.loopRefusal := by rfl'
-- A non-literal step (the pin's "undefined behavior" path).
#guard (Unroll.dynamic? [] (loop [.integer 0, .ident `n, .ident `k])).isNone
-- A body of two statements, and a body that binds a name.
#guard (Unroll.dynamic? [] (loop [.ident `n] [site, site])).isNone
#guard (Unroll.dynamic? [] (loop [.ident `n]
  [.assign (.variable `old) (.call `T.atom_add [.pos (idx `out [.integer 0]), .pos (.integer 1)])])).isNone
-- A `T.vectorized` loop and a `while` loop around a site.
#guard (Unroll.dynamic? [] (.loop [`i] `T.vectorized [.pos (.ident `n)] [site])).isNone
example : walk [.whileLoop (.binary .lt (.ident `i) (.ident `n)) [site]] (frame []) =
    .error Nested.loopRefusal := by rfl'
-- A negative iteration value: unit iterations hold natural numbers.
example : walk [loop [.neg (.integer 2), .integer 1]] (frame []) = .error Unroll.valueRefusal := by
  rfl'
-- A shadowed binder, an unbound name, a zero step.
example : walk [loop [.ident `n]] (frame [(`n, .integer 2)] [`i]) =
    .error "duplicate or shadowed loop binder" := by rfl'
example : (walk [loop [.ident `n]] (frame [])).toOption = none := by rfl'
example : walk [loop [.integer 0, .ident `n, .integer 0]] (frame [(`n, .integer 2)]) =
    .error "zero loop step" := by rfl'

end TileScaleCursorLoopDynamicTests
